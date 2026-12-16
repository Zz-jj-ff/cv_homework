"""Small RGB-only VLM payloads. This module never reads simulator state."""
import ast
import base64
import os
import re
from pathlib import Path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


LEGACY_DIAG_PROTOCOL = 'strict_grasp_v7_lateral'
BASE_DIAG_PROTOCOL = 'structured_action_evidence_v8'
# Ablation switch: ABLATE_VISION=1 removes both RGB frames from the diagnosis payload.
# The prompt-version tag records the ablation so cached diagnoses and metrics never mix.
ABLATE_VISION = os.getenv('ABLATE_VISION', '0') == '1'
ABLATE_AFTER_ONLY = os.getenv('ABLATE_AFTER_ONLY', '0') == '1'
DIAG_PROMPT_VERSION = (
    BASE_DIAG_PROTOCOL
    + ('_novision' if ABLATE_VISION else '')
    + ('_afteronly' if ABLATE_AFTER_ONLY and not ABLATE_VISION else '')
)


def diagnostic_protocol(structured=False, mode=None):
    base = BASE_DIAG_PROTOCOL if structured else LEGACY_DIAG_PROTOCOL
    if structured and os.getenv("CV_COMPACT_DIAG") == "1":
        base += "_compact"
    if mode == "ExecTyped":
        return base + "_execution_only"
    if mode == "Temporal":
        base += "_temporal_v1"
    return (
        base
        + ('_novision' if ABLATE_VISION else '')
        + ('_afteronly' if ABLATE_AFTER_ONLY and not ABLATE_VISION else '')
    )

def has_numeric_repair(text):
    return isinstance(text, str) and re.search(r'\b[xyz]\s*[+-]=\s*(?:\d+(?:\.\d*)?|\.\d+)', text) is not None


def validate_vlm_messages(messages, max_characters=None):
    images = 0
    characters = 0
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            characters += len(content)
        elif isinstance(content, list):
            for part in content:
                if part.get('type') == 'image_url':
                    images += 1
                elif part.get('type') == 'text':
                    characters += len(part.get('text', ''))
                else:
                    raise ValueError('Unsupported VLM content type')
        else:
            raise ValueError('Unsupported VLM message content')
    if images > 2:
        raise ValueError(f'VLM input rejected: image_count={images}, maximum is 2')
    if max_characters is None:
        max_characters = int(os.getenv('VLM_TEXT_MAX_CHARS', '6000'))
    if max_characters <= 0:
        raise ValueError('VLM text character limit must be positive')
    if characters > max_characters:
        raise ValueError(
            f'VLM input rejected: text_characters={characters}, maximum is {max_characters}'
        )
    return {'image_count': images, 'text_characters': characters}


def available_action_pairs(events, preferred_camera='cam_head'):
    if preferred_camera not in {'cam_head', 'cam_left_wrist'}:
        raise ValueError('VLM_CAMERA must be cam_head or cam_left_wrist')
    if isinstance(events, dict):
        events = [events]
    usable = []
    for event in events:
        cameras = [preferred_camera] + [cam for cam in ('cam_head', 'cam_left_wrist') if cam != preferred_camera]
        camera = next((cam for cam in cameras if event.get('before', {}).get(cam) and event.get('after', {}).get(cam)), None)
        if camera is not None:
            usable.append((event, camera))
    return usable


def select_action_pair(events, preferred_camera='cam_head'):
    usable = available_action_pairs(events, preferred_camera)
    return usable[-1] if usable else None


def backtracking_pairs(events, preferred_camera='cam_head'):
    usable = available_action_pairs(events, preferred_camera)
    return list(reversed(usable))


def _rgb_change_evidence(event, camera, folder):
    """Compute a camera-only change summary; no simulator state is involved."""
    try:
        import numpy as np
        from PIL import Image

        before = Image.open(Path(folder) / event['before'][camera]).convert('RGB')
        after = Image.open(Path(folder) / event['after'][camera]).convert('RGB')
        size = (64, 64)
        before = np.asarray(before.resize(size), dtype=np.float32)
        after = np.asarray(after.resize(size), dtype=np.float32)
        difference = np.abs(after - before).mean(axis=2)
        return {
            'mean_abs_pixel_delta_0_255': round(float(difference.mean()), 2),
            'changed_pixel_fraction': round(float((difference > 12).mean()), 3),
        }
    except Exception as exc:
        return {'error': type(exc).__name__}


def task_progress_evidence(event, camera, folder):
    """Image-only progress proxy used as an auxiliary false-failure filter."""
    change = _rgb_change_evidence(event, camera, folder)
    if 'error' in change:
        return {'value': None, 'source': 'rgb_change_heuristic', **change}
    mean_delta = change['mean_abs_pixel_delta_0_255']
    fraction = change['changed_pixel_fraction']
    value = min(1.0, 0.65 * min(1.0, fraction * 4.0) + 0.35 * min(1.0, mean_delta / 48.0))
    return {
        'value': round(value, 3),
        'source': 'rgb_change_heuristic',
        'mean_abs_pixel_delta_0_255': mean_delta,
        'changed_pixel_fraction': fraction,
    }


def temporal_window(events, event, camera):
    """For lift/place, include the preceding gripper transition in the two-frame window."""
    index = event['index']
    previous = next((item for item in events if item['index'] == index - 1), None)
    if not previous or camera not in previous.get('before', {}):
        return event
    if not any(name in event['action'] for name in ('move_by_displacement', 'safe_place', 'move_to_pose')):
        return event
    if not any(name in previous['action'] for name in ('safe_grasp', 'open_gripper', 'close_gripper')):
        return event
    def arms(action):
        return set(re.findall(r"""ArmTag\(['"](left|right)['"]\)""", action))
    if not arms(previous['action']).intersection(arms(event['action'])):
        return event
    return dict(event, before=previous['before'], previous_action=previous['action'],
                window_start=previous['index'])


def build_action_pair_messages(event, camera, folder, structured=False,
                               max_characters=None, mode=None):
    no_vision = ABLATE_VISION or mode == "ExecTyped"
    tree = ast.parse(event['action'], mode='eval')
    action_names = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    closing = 'close_gripper' in action_names or 'safe_grasp' in action_names
    if structured:
        system = (
            'Inspect one action from before/after RGB. Return JSON only with exactly '
            'action_index,status,suggested_repair. status is '
            'ok/misaligned/grasp_empty/slip/collision/execution_not_performed/unknown. '
            'Use execution evidence and visible change, not hidden simulator state. '
            'Occluded=>unknown. A grasp action is never ok unless the target moves with the gripper. '
            'For grasp_empty/misaligned include a short trial delta such as '
            'x-=0.12, y+=0.05; it is a hypothesis, not measured coordinates.'
        )
        action_names_for_effect = action_names
        if 'safe_grasp' in action_names_for_effect or 'close_gripper' in action_names_for_effect:
            expected_effect = 'grasp_and_hold'
        elif 'open_gripper' in action_names_for_effect:
            expected_effect = 'release_object'
        else:
            expected_effect = 'intended_motion'
        evidence = {
            'action_index': event['index'],
            'action': event['action'],
            'plan_success': event.get('plan_success'),
            'move_returned': event.get('move_returned'),
            'expected_effect': expected_effect,
        }
        if no_vision:
            system = (
                "Use only the action and its execution flags. Return JSON with exactly "
                "action_index,status,suggested_repair (string). Status is ok/misaligned/"
                "grasp_empty/slip/collision/execution_not_performed/unknown. "
                "Use unknown when the log is insufficient."
            )
        elif ABLATE_AFTER_ONLY:
            system = system.replace("before/after RGB", "a single after-action RGB frame")
        else:
            evidence['rgb_change'] = _rgb_change_evidence(event, camera, folder)
            evidence['task_progress'] = task_progress_evidence(event, camera, folder)
            if 'window_start' in event:
                evidence['window_start'] = event['window_start']
                evidence['previous_action'] = event['previous_action']
                system += (
                    " Frames span before previous_action to after action. Check whether "
                    "the object followed the gripper or was released prematurely. "
                    "Report the observed effect at action_index, not the upstream repair index."
                )
        text = json_dumps(evidence)
    else:
        system = (
            'Before/after. JSON only: action_index, '
            'status(ok/misaligned/grasp_empty/slip/collision/execution_not_performed/unknown), '
            'suggested_repair(<=100 chars). Occluded=>unknown.'
        )
        if closing:
            system += (
                ' close_gripper still on table or not following=>misaligned/grasp_empty, never ok; '
                'ok needs grip+displacement.'
            )
        else:
            system += ' Move/open alone is not a grasp attempt.'
            if 'open_gripper' in action_names:
                system += (
                    ' For a pick-and-place policy, an unintended release that causes the '
                    'object to stop following the gripper is slip.'
                )
        system += (
            " Failure: trial deltas for the misaligned axes, e.g. 'x-=0.12, y+=0.05'; "
            'x/y lateral, z above. Not measured.'
        )
        text = f'{event["index"]}: {event["action"]}'
    content = [{'type': 'text', 'text': text}]
    if no_vision:
        content.append({'type': 'text', 'text': 'No frames.'})
    elif ABLATE_AFTER_ONLY:
        encoded = base64.b64encode((Path(folder)/event['after'][camera]).read_bytes()).decode()
        content.append({
            'type': 'text',
            'text': 'After-action RGB only; prior state is unavailable.'
        })
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+encoded}})
    else:
        for stage in ('before', 'after'):
            encoded = base64.b64encode((Path(folder)/event[stage][camera]).read_bytes()).decode()
            content.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+encoded}})
    if structured and os.getenv('CV_COMPACT_DIAG') == '1':
        content.append({
            'type': 'text',
            'text': 'Output only these three JSON fields: action_index (integer), '
                    'status (one allowed label), suggested_repair (short string, empty for ok/unknown). '
                    'Do not echo input fields. If both plan_success and move_returned are false, '
                    'label execution_not_performed. Do not infer contact from a planner failure.',
        })
    messages = [{'role':'system','content':system}, {'role':'user','content':content}]
    stats = validate_vlm_messages(messages, max_characters=max_characters)
    expected_images = 0 if no_vision else (1 if ABLATE_AFTER_ONLY else 2)
    if stats['image_count'] != expected_images:
        raise ValueError(
            f'Action diagnosis expected {expected_images} images, got {stats["image_count"]}'
        )
    return messages, stats


def json_dumps(value):
    import json
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
