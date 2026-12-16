#!/usr/bin/env python3
"""Isolated B1/B2/B3/Ours runner. Only permitted feedback reaches models."""
import argparse
import ast
import base64
import copy
import hashlib
import math
import contextlib
import difflib
import importlib
import json
import os
from pathlib import Path
import random
import re
import sys
import textwrap
import traceback
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT = Path(__file__).resolve().parent.parent
# Official code_gen uses legacy absolute sibling imports (e.g. gpt_agent).
# Keep the compatibility path local to this entry point; official files stay read-only.
if str(ROOT / 'code_gen') not in sys.path:
    sys.path.append(str(ROOT / 'code_gen'))
# Repair stale editable-install paths without changing the installed environment.
if (ROOT / 'envs/curobo/src/curobo').is_dir():
    sys.path.append(str(ROOT / 'envs/curobo/src'))
OUTPUTS = Path(__file__).resolve().parent / 'outputs'
from cv_homework.action_runtime import SAFE_SKILLS, evaluate_action
from cv_homework.api_candidates import candidates_for_failure
from cv_homework.planner_fallback import mplib_planner_fallback
from cv_homework.utils import (
    validate_vlm_messages,
    temporal_window,
    ABLATE_VISION,
    ABLATE_AFTER_ONLY,
    select_action_pair,
    build_action_pair_messages,
    backtracking_pairs,
    diagnostic_protocol,
    has_numeric_repair,
    task_progress_evidence,
)
API_LOG = None
RT_FALLBACK_INSTALLED = False


def api_event(event):
    print('[API] ' + json.dumps(event, ensure_ascii=False), flush=True)
    if API_LOG is not None:
        with API_LOG.open('a', encoding='utf-8') as log:
            log.write(json.dumps(event, ensure_ascii=False) + '\n')


CAMERAS = {'cam_head': 'head_camera', 'cam_left_wrist': 'left_camera'}
ALLOWED = {
    'move', 'move_to_pose', 'move_by_displacement', 'open_gripper',
    'close_gripper', 'back_to_origin', *SAFE_SKILLS,
}
FAILURE_STATUSES = {
    'grasp_empty', 'misaligned', 'slip', 'collision',
    'execution_not_performed',
}
MODES = ('B1', 'B2', 'B3', 'B3T', 'Ours', 'ExecTyped', 'Temporal', 'LiftMotion')


def uses_structured_evidence(mode):
    """Only the improved condition receives action-conditioned evidence."""
    return mode in {'Ours', 'ExecTyped', 'Temporal'}


def allows_typed_repair(mode):
    """B3T aligns B3's visual input with Ours' local repair capability."""
    return mode in {'B3T', 'Ours', 'ExecTyped', 'Temporal', 'LiftMotion'}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def request_settings(prefix, budget_name, default_budget):
    """Return reproducible model settings without persisting credentials."""
    model = os.getenv(prefix + '_MODEL', os.getenv('OPENAI_MODEL', 'gpt-4o'))
    endpoint = os.getenv(
        prefix + '_BASE_URL',
        os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1'),
    )
    timeout = float(os.getenv(prefix + '_TIMEOUT', '600'))
    retries = 0 if prefix == 'VLM' else int(os.getenv(prefix + '_MAX_RETRIES', '0'))
    max_tokens = int(os.getenv(budget_name, str(default_budget)))
    key_name = 'VLM_API_KEY or OPENAI_API_KEY' if prefix == 'VLM' else 'OPENAI_API_KEY'
    return {
        'model': model,
        'base_url': endpoint,
        'temperature': 0,
        'timeout_seconds': timeout,
        'max_retries': retries,
        'budget_variable': budget_name,
        'max_tokens': max_tokens,
        'credential_source': key_name,
    }


def audited_messages(messages, image_files=None):
    """Serialize full text prompts while replacing base64 images with file refs."""
    image_files = list(image_files or [])
    image_index = 0
    audited = []
    for message in messages:
        content = message.get('content')
        if isinstance(content, str):
            audited_content = content
        else:
            audited_content = []
            for part in content:
                if part.get('type') == 'text':
                    audited_content.append({'type': 'text', 'text': part.get('text', '')})
                elif part.get('type') == 'image_url':
                    reference = image_files[image_index] if image_index < len(image_files) else None
                    image_index += 1
                    audited_content.append({
                        'type': 'image_reference',
                        'file': str(reference) if reference is not None else None,
                        'note': 'Base64 omitted; the referenced PNG is retained with the run.',
                    })
        audited.append({'role': message.get('role'), 'content': audited_content})
    return audited


class OutputTruncatedError(ValueError):
    """Incomplete output is rejected; there is no automatic length retry."""


def official_call(messages, vision=False, **request_options):
    """Reuse official generate(), replacing only credential/endpoint/model binding."""
    if vision:
        validate_vlm_messages(messages)  # Guard before constructing an SDK client or sending data.
    if API_LOG and API_LOG.exists():
        used = sum(json.loads(line).get('event') == 'request_started'
                   for line in API_LOG.read_text().splitlines())
        if used >= int(os.getenv('CV_MAX_REQUESTS', '1000')):
            raise ValueError('Per-instance model request budget exhausted')
    from code_gen import gpt_agent
    from openai import OpenAI
    key = (os.getenv('VLM_API_KEY') or os.getenv('OPENAI_API_KEY')) if vision else os.getenv('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('Missing VLM_API_KEY / OPENAI_API_KEY' if vision else 'Missing OPENAI_API_KEY')
    prefix = 'VLM' if vision else 'OPENAI'
    budget_name = request_options.pop('_budget_name', prefix + '_MAX_TOKENS')
    model = os.getenv(prefix + '_MODEL', os.getenv('OPENAI_MODEL', 'gpt-4o'))
    endpoint = os.getenv(prefix + '_BASE_URL', os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1'))
    timeout = float(os.getenv(prefix + '_TIMEOUT', '600'))
    retries = 0 if vision else int(os.getenv(prefix + '_MAX_RETRIES', '0'))
    token_limit = int(os.getenv(prefix + '_MAX_TOKENS', '4096'))
    if timeout <= 0 or token_limit <= 0 or retries < 0:
        raise ValueError('Timeout and token limit must be positive; retries must be nonnegative')
    client = OpenAI(api_key=key, base_url=endpoint, timeout=timeout, max_retries=retries)

    class CompletionAdapter:
        def create(self, **kwargs):
            kwargs['model'] = model
            kwargs['max_tokens'] = token_limit
            kwargs.update(request_options)
            parts = [part for msg in messages if isinstance(msg.get('content'), list)
                     for part in msg['content']]
            metadata = {'stage': 'vision' if vision else 'text_generation_or_repair',
                        'budget_variable': budget_name,
                        'model': model, 'timeout_seconds': timeout, 'max_retries': retries,
                        'max_tokens': kwargs['max_tokens'],
                        'text_characters': sum(len(msg['content']) for msg in messages if isinstance(msg.get('content'), str)) + sum(len(part.get('text', '')) for part in parts),
                        'image_count': sum(part.get('type') == 'image_url' for part in parts)}
            api_event({'event': 'request_started', **metadata})
            started = time.monotonic()
            try:
                response = client.chat.completions.create(**kwargs)
                usage = getattr(response, 'usage', None)
                if usage is not None:
                    metadata['token_usage'] = {name: getattr(usage, name, None) for name in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
                    details = getattr(usage, 'completion_tokens_details', None)
                    if details is not None:
                        metadata['token_usage']['reasoning_tokens'] = getattr(details, 'reasoning_tokens', None)
                metadata['finish_reason'] = response.choices[0].finish_reason
                if response.choices[0].finish_reason == 'length':
                    raise OutputTruncatedError(f'Model output truncated at {kwargs["max_tokens"]} tokens; controlling variable: {budget_name}')
                api_event({'event': 'request_finished', **metadata,
                           'elapsed_seconds': round(time.monotonic() - started, 2),
                           'finish_reason': response.choices[0].finish_reason})
                return response
            except Exception as exc:
                api_event({'event': 'request_failed', **metadata,
                           'elapsed_seconds': round(time.monotonic() - started, 2),
                           'error_type': type(exc).__name__,
                           'cause_type': type(exc.__cause__).__name__ if exc.__cause__ else None,
                           'status_code': getattr(exc, 'status_code', None)})
                raise

    class ClientAdapter:
        class Chat:
            completions = CompletionAdapter()
        chat = Chat()

    original = gpt_agent.OpenAI
    try:
        gpt_agent.OpenAI = lambda **_kwargs: ClientAdapter()
        return gpt_agent.generate(messages, gpt='openai', temperature=0)
    finally:
        gpt_agent.OpenAI = original
        client.close()


def structured_call(messages, *, vision, token_env, default):
    """One bounded request; no token escalation or automatic length retry."""
    budget = int(os.getenv(token_env, str(default)))
    if budget <= 0:
        raise ValueError('Output token budget must be positive')
    if vision:
        validate_vlm_messages(messages)
    return official_call(messages, vision=vision, max_tokens=budget,
                         response_format={'type': 'json_object'}, _budget_name=token_env)


def api_documentation(include_safe=True):
    try:
        from code_gen.prompt import AVAILABLE_ENV_FUNCTION
        docs = {k: v for k, v in AVAILABLE_ENV_FUNCTION.items() if k in ALLOWED}
    except ImportError:
        # Keep offline contract tests dependency-free. Real generation still requires
        # the official repository environment, where the richer docs are loaded.
        docs = {
            'move': 'self.move(action_tuple_left, action_tuple_right=None).',
            'open_gripper': 'self.open_gripper(arm_tag, pos=1.0).',
            'close_gripper': 'self.close_gripper(arm_tag, pos=0.0).',
            'move_by_displacement': 'self.move_by_displacement(arm_tag, x=0, y=0, z=0).',
            'back_to_origin': 'self.back_to_origin(arm_tag).',
        }
    docs['move_to_pose'] = 'self.move_to_pose(arm_tag: ArmTag, target_pose: list[7 floats]) -> action tuple; xyz in meters, quaternion qw,qx,qy,qz.'
    if include_safe:
        docs['safe_grasp'] = (
            'self.safe_grasp(arm_tag: ArmTag, object_name: str="left_bottle"|"right_bottle", '
            'pre_grasp_dis: float=0.08) -> action tuple. The skill resolves the target '
            'internally; no actor handle or pose is returned to generated code.'
        )
        docs['safe_place'] = (
            'self.safe_place(arm_tag: ArmTag, object_name: str, target_name: str='
            '"left_target"|"right_target") -> action tuple. The skill resolves the held '
            'actor and task target internally; no hidden pose is returned.'
        )
        docs['safe_click'] = (
            'self.safe_click(object_name: str="bell") -> action tuple for click_bell. '
            'The operator-side skill selects the arm from the official actor pose and '
            'returns only an executable action sequence; no pose is exposed.'
        )
    return json.dumps(docs, ensure_ascii=False)


def safe_alias_documentation(task_name):
    if task_name == 'pick_dual_bottles':
        return (
            'Opaque aliases: left_bottle -> left arm, right_bottle -> right arm, '
            'left_target/right_target are task targets. Safe example sequence: '
            'grasp both with safe_grasp, lift both with move_by_displacement(z=0.1), '
            'then place each with safe_place.'
        )
    if task_name == 'click_bell':
        return (
            'Opaque alias: bell. Safe sequence: use one '
            'self.move(self.safe_click("bell")) action. The skill selects the arm '
            'internally and exposes no actor pose.'
        )
    return 'No semantic aliases are registered for this task; use low-level primitives only.'


def parse_function(source, allow_safe_skills=True):
    source = source.strip()
    if source.startswith('```'):
        source = source.split('\n', 1)[1].rsplit('```', 1)[0]
    tree = ast.parse(textwrap.dedent(source))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('Return exactly def play_once(self), without imports or class')
    fn = tree.body[0]
    if (fn.name != 'play_once' or len(fn.args.args) != 1 or fn.args.args[0].arg != 'self'
            or fn.decorator_list or fn.returns or fn.args.defaults or fn.args.kwonlyargs
            or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or fn.args.args[0].annotation):
        raise ValueError('Expected plain def play_once(self)')
    if not 1 <= len(fn.body) <= 40:
        raise ValueError('Expected 1..40 move statements')
    for statement in fn.body:
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == 'move'):
            raise ValueError('Only self.move(...) statements allowed')
    for node in ast.walk(fn):
        if not isinstance(node, (ast.FunctionDef, ast.arguments, ast.arg, ast.Expr, ast.Call,
                                 ast.Attribute, ast.Name, ast.Load, ast.Constant, ast.List,
                                 ast.Tuple, ast.keyword, ast.UnaryOp, ast.USub)):
            raise ValueError(f'Forbidden syntax: {type(node).__name__}')
        if isinstance(node, ast.Name) and node.id not in {'self', 'ArmTag'}:
            raise ValueError('No state, builtins, or external names allowed')
        allowed_actions = ALLOWED if allow_safe_skills else ALLOWED - SAFE_SKILLS
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name)
                and node.value.id == 'self' and node.attr in allowed_actions):
            raise ValueError('State access prohibited')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id != 'ArmTag' or len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant) or node.args[0].value not in {'left', 'right'}:
                    raise ValueError('Invalid ArmTag')
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError('Invalid call')
            if any(k.arg is None for k in node.keywords):
                raise ValueError('No argument expansion')
    return fn


def canonical(source, audit_folder=None, allow_safe_skills=True):
    fn = (checked_policy(
        source, audit_folder, 'source_validation',
        allow_safe_skills=allow_safe_skills,
    ) if audit_folder else parse_function(
        source, allow_safe_skills=allow_safe_skills
    ))
    return ast.unparse(fn) + '\n'


def image_part(path):
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(Path(path).read_bytes()).decode()}}


def json_reply(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    return json.loads(text)


def diagnose(description, events, folder, structured=False, mode=None):
    """Diagnose only the last interaction, from one camera's before/after pair."""
    if mode == 'ExecTyped' or ABLATE_VISION:
        actions = [events] if isinstance(events, dict) else events
        selected = (actions[-1], None) if actions else None
    else:
        selected = select_action_pair(events, os.getenv('VLM_CAMERA', 'cam_head'))
    if selected is None:
        return {'action_index': None, 'status': 'unknown', 'suggested_repair': 'No usable RGB pair.'}
    event, camera = selected
    protocol = diagnostic_protocol(structured, mode)
    messages, stats = build_action_pair_messages(
        event, camera, folder, structured=structured, mode=mode
    )
    before = event['before'][camera] if stats['image_count'] == 2 else None
    after = event['after'][camera] if stats['image_count'] else None
    save(folder / 'vlm_input.json', {'protocol': protocol, 'action_index': event['index'],
         'camera': camera, 'before': before, 'after': after, **stats})
    save(folder / f'diagnosis_input_{event["index"]:03d}.json', {
        'protocol': protocol,
        'action_index': event['index'],
        'camera': camera,
        'dispatch': 'vision_model',
        'response_format': {'type': 'json_object'},
        'request': request_settings('VLM', 'VLM_DIAG_MAX_TOKENS', 512),
        'messages': audited_messages(
            messages,
            image_files=[name for name in (before, after) if name],
        ),
        **stats,
    })
    raw_response = structured_call(
        messages, vision=True, token_env='VLM_DIAG_MAX_TOKENS', default=512
    )
    (folder / f'diagnosis_response_{event["index"]:03d}.txt').write_text(
        raw_response, encoding='utf-8'
    )
    result = json_reply(raw_response)
    if not isinstance(result, dict) or set(result) != {'action_index', 'status', 'suggested_repair'}:
        raise ValueError('VLM must return one compact diagnostic object')
    index = result['action_index']
    if index is not None and (type(index) is not int or index != event['index']):
        raise ValueError('VLM diagnosis must refer only to the selected action')
    if result['status'] not in {'ok', 'unknown', *FAILURE_STATUSES}:
        raise ValueError('Invalid diagnostic status')
    if result['suggested_repair'] is None and result['status'] in {'ok', 'unknown'}:
        result['suggested_repair'] = ''
    if not isinstance(result['suggested_repair'], str):
        raise ValueError('VLM suggested_repair must be text')
    result['suggested_repair'] = result['suggested_repair'][:100]
    require_numeric = not structured
    if (require_numeric
            and result['status'] in {'grasp_empty', 'misaligned'}
            and result['action_index'] is not None
            and not has_numeric_repair(result['suggested_repair'])):
        if os.getenv('B3_STRICT_DELTA', '0') == '1':
            raise ValueError('Failure repair advice must include a trial numeric delta such as z-=0.02')
        result['status'] = 'unknown'
        result['action_index'] = None
    if result['status'] in {'unknown', 'ok'}:
        result['action_index'] = None
    return result


def backtrack_diagnose(description, events, folder, structured=False, mode=None):
    """Walk backward within a fixed action budget; reuse matching saved diagnoses."""
    budget = int(os.getenv('B3_BACKTRACK_BUDGET', '4'))
    if not 1 <= budget <= 40:
        raise ValueError('B3_BACKTRACK_BUDGET must be 1..40 actions per attempt')
    if mode == 'ExecTyped' or ABLATE_VISION:
        pairs = [(event, None) for event in reversed(events)]
    else:
        pairs = backtracking_pairs(events, os.getenv('VLM_CAMERA', 'cam_head'))
    anchor = os.getenv('B3_BACKTRACK_ANCHOR', 'tail')
    if anchor not in {'tail', 'grasp'}:
        raise ValueError('B3_BACKTRACK_ANCHOR must be tail or grasp')
    if anchor == 'grasp' and pairs:
        # Start at the last grasp attempt: a long trailing tail of pure moves would
        # otherwise consume the whole budget before any gripper action is inspected.
        start = next((position for position, (event, _) in enumerate(pairs)
                      if 'close_gripper' in event['action']), None)
        if start is not None:
            pairs = pairs[start:]
    protocol = diagnostic_protocol(structured, mode)
    path = folder / 'backtracking.json'
    old = json.loads(path.read_text()) if path.exists() else {}
    if old and old.get('protocol') != protocol:
        save(folder / ('backtracking_previous_' + str(time.time_ns()) + '.json'), old)
    cache = {
        step['fingerprint']: step
        for step in old.get('steps', [])
        if 'diagnosis' in step
    } if old.get('protocol') == protocol else {}
    trace = {'protocol': protocol, 'anchor': anchor, 'budget': budget,
             'candidates': len(pairs), 'steps': [], 'outcome': 'running'}
    save(path, trace)
    for event, camera in pairs[:budget]:
        paired = mode != 'ExecTyped' and not ABLATE_VISION and not ABLATE_AFTER_ONLY
        if mode == 'Temporal' and paired:
            event = temporal_window(events, event, camera)
        key = [protocol, event['index'], event['action'], event.get('previous_action'),
               event.get('plan_success'), event.get('move_returned'), camera]
        digest = hashlib.sha256(json.dumps(key).encode())
        if mode != 'ExecTyped' and not ABLATE_VISION:
            if paired:
                digest.update((folder / event['before'][camera]).read_bytes())
            digest.update((folder / event['after'][camera]).read_bytes())
        fingerprint = digest.hexdigest()
        step = {'action_index': event['index'], 'action': event['action'], 'camera': camera, 'fingerprint': fingerprint}
        trace['steps'].append(step)
        save(path, trace)
        try:
            cached = cache.get(fingerprint)
            cached_is_usable = cached and (
                cached['diagnosis']['status'] not in {'grasp_empty', 'misaligned'}
                or cached['diagnosis'].get('action_index') is None
                or not structured
                or has_numeric_repair(cached['diagnosis'].get('suggested_repair'))
            )
            if cached_is_usable:
                result, source = cached['diagnosis'], 'cache'
            else:
                result, source = diagnose(
                    description, event, folder, structured=structured, mode=mode
                ), 'vlm'
            progress = (
                task_progress_evidence(event, camera, folder)
                if structured and paired
                else {'value': None, 'source': 'disabled_or_unsupported'}
            )
            step['progress'] = progress
            progress_value = progress.get('value')
            progress_filter_enabled = os.getenv('ABLATE_PROGRESS', '0') != '1'
            non_grasp_action = not any(
                name in event['action'] for name in ('close_gripper', 'safe_grasp')
            )
            if (progress_filter_enabled and structured
                    and result['status'] in {'misaligned', 'grasp_empty'}
                    and non_grasp_action
                    and progress_value is not None
                    and progress_value >= 0.35):
                step['progress_filter'] = {
                    'decision': 'suppressed_possible_false_failure',
                    'original_status': result['status'],
                    'progress_value': progress_value,
                }
                result = {
                    'action_index': None,
                    'status': 'unknown',
                    'suggested_repair': 'progress filter suppressed possible false failure',
                }
            step.update(diagnosis=result, source=source)
            failure = (result['status'] in FAILURE_STATUSES
                       and type(result['action_index']) is int and result['action_index'] == event['index'])
            step['decision'] = 'repair' if failure else 'backtrack'
            api_event({'event': 'failure_backtracking', 'action_index': event['index'],
                       'status': result['status'], 'decision': step['decision'], 'source': source})
            if failure:
                trace['outcome'] = 'failure_found'
                trace['selected_action_index'] = event['index']
                save(path, trace)
                return result
            save(path, trace)
        except Exception as exc:
            step.update(decision='error', error_type=type(exc).__name__)
            trace['outcome'] = 'diagnosis_error'
            save(path, trace)
            raise
    trace['outcome'] = 'budget_exhausted' if len(pairs) > budget else 'actions_exhausted'
    save(path, trace)
    return {'action_index': None, 'status': 'unknown', 'suggested_repair': trace['outcome']}


def fixed_location_diagnosis(code):
    """Ablation: replace visual failure localization with a fixed rule.

    The module under test (backtracking + per-action VLM inspection) is removed;
    the repair always targets the last statement of the policy, whatever failed.
    """
    fn = parse_function(code)
    index = max((position for position, statement in enumerate(fn.body)
                 if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'close_gripper' for node in ast.walk(statement))), default=len(fn.body) - 1)
    return {'action_index': index, 'status': 'misaligned',
            'suggested_repair': 'ablation: no visual localization; grip prior targets the last close_gripper action'}


def visual_score(description, frames, folder):
    content = [{'type': 'text', 'text': f'Task: {description}. Judge completion ONLY from final RGB. Return JSON {{"completed": true/false/null, "evidence": "..."}}. Use null when uncertain; no hidden state assumptions.'}]
    for camera, name in list(frames.items())[:2]:
        content += [{'type': 'text', 'text': camera}, image_part(folder / name)]
    value = json_reply(structured_call([{'role': 'user', 'content': content}], vision=True, token_env='VLM_EVAL_MAX_TOKENS', default=512))
    if type(value.get('completed')) not in (bool, type(None)) or not isinstance(value.get('evidence'), str):
        raise ValueError('Invalid visual evaluation')
    return value


def capture(env, folder, label):
    import numpy as np
    from PIL import Image
    env._update_render()
    env.cameras.update_picture()
    rgb = env.cameras.get_rgb()  # RGB only; never get_obs(), extrinsics, pose, or success.
    names = {}
    for alias, official in CAMERAS.items():
        pixels = np.asarray(rgb[official]['rgb'])
        if pixels.dtype != np.uint8:
            pixels = (np.clip(pixels, 0, 1) * 255).astype(np.uint8)
        name = label + '_' + alias + '.png'
        Image.fromarray(pixels[:, :, :3]).save(folder / name)
        names[alias] = name
    return names


def simulator_success(env):
    """Operator-only task truth. Never place this value in model feedback."""
    try:
        return bool(env.check_success())
    except TypeError:
        return None
    except Exception as exc:
        return 'error:' + type(exc).__name__


def install_rt_fallback():
    """Apply SAPIEN rasterization shims after torch, not during interpreter startup."""
    global RT_FALLBACK_INSTALLED
    if RT_FALLBACK_INSTALLED or os.getenv('RT_FALLBACK') != '1':
        return
    import sapien.render as render

    render.set_camera_shader_dir = lambda *args, **kwargs: None
    for name in (
        'set_ray_tracing_samples_per_pixel',
        'set_ray_tracing_path_depth',
        'set_ray_tracing_denoiser',
    ):
        if hasattr(render, name):
            setattr(render, name, lambda *args, **kwargs: None)
    os.environ['RT_FALLBACK_APPLIED'] = '1'
    RT_FALLBACK_INSTALLED = True


def classify_execution(record):
    """Separate infrastructure, execution, and task failure."""
    if not record.get('setup_finished'):
        return 'environment_setup'
    if record.get('exception'):
        return 'policy_exception'
    if record.get('plan_failure_index') is not None:
        return 'execution_not_performed'
    if record.get('task_success') is True:
        return 'success'
    if record.get('task_success') is False:
        return 'task_failure'
    return 'unknown'


def note_plan_failure(record, action_index, plan_success):
    """Record the first unsuccessful action exactly once.

    The record initializes ``plan_failure_index`` to None, so testing key
    presence would never update it. Keeping this rule in one helper also makes
    the operator verifier use the same semantics as the agent runner.
    """
    if plan_success is False and record.get('plan_failure_index') is None:
        record['plan_failure_index'] = action_index


def configuration(task_name, folder):
    import yaml
    cfg_dir = ROOT / 'env_cfg/task_config'
    args = yaml.safe_load((cfg_dir / 'demo_clean.yml').read_text())
    mapping = yaml.safe_load((cfg_dir / '_embodiment_config.yml').read_text())
    embodiment = args['embodiment']
    if len(embodiment) not in (1, 3):
        raise ValueError('Unsupported embodiment configuration')
    for side, index in [('left', 0), ('right', 0 if len(embodiment) == 1 else 1)]:
        robot_path = (ROOT / mapping[embodiment[index]]['file_path']).resolve()
        args[side + '_robot_file'] = str(robot_path)
        args[side + '_embodiment_config'] = yaml.safe_load((robot_path / 'config.yml').read_text())
    args.update(task_name=task_name, dual_arm_embodied=len(embodiment) == 1,
                embodiment_name='+'.join(embodiment[:1] if len(embodiment) == 1 else embodiment[:2]),
                need_plan=True, save_path=str(folder), save_data=False, collect_data=False,
                eval_video_log=False, render_freq=0, data_type={'rgb': True})
    if len(embodiment) == 3:
        args['embodiment_dis'] = embodiment[2]
    return args


@contextlib.contextmanager
def relocated_planner_configs(folder):
    """Copy robot planner YAML into outputs and relocate stale asset paths."""
    import yaml
    module = importlib.import_module('envs.robot.robot')
    original = module.CuroboPlanner
    config_dir = folder / 'planner_configs'
    config_dir.mkdir(exist_ok=True)

    def relocate(value):
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str):
            value = value.replace('${ASSETS_PATH}', str(ROOT))
            if '/RoboTwin/assets/' in value:
                return str(ROOT / 'assets' / value.split('/RoboTwin/assets/', 1)[1])
        return value

    def factory(*args, **kwargs):
        path = Path(kwargs['yml_path'])
        target = config_dir / path.name
        target.write_text(yaml.safe_dump(relocate(yaml.safe_load(path.read_text()))))
        kwargs['yml_path'] = str(target)
        return original(*args, **kwargs)

    module.CuroboPlanner = factory
    try:
        yield
    finally:
        module.CuroboPlanner = original


def sanitized_exception_message(exc):
    """Expose useful API type errors without copying arbitrary runtime values."""
    message = str(exc)
    patterns = [r"'[A-Za-z_][A-Za-z_0-9]*' object has no attribute '[A-Za-z_][A-Za-z_0-9]*'",
                r"[A-Za-z_][A-Za-z_0-9.]*\(\) got an unexpected keyword argument '[A-Za-z_][A-Za-z_0-9]*'"]
    if isinstance(exc, (AttributeError, TypeError)) and any(re.fullmatch(pattern, message) for pattern in patterns):
        return message
    return 'Execution failed; internal exception text withheld to avoid state leakage.'


def execute(task_name, code, seed, folder, probe=False, candidate_factory=None):
    """Execute validated straight-line actions; no environment object reaches generated code."""
    if not probe and candidate_factory is None:
        checked_policy(code, folder, 'before_execution')
    execution_started = time.time()
    record = {'seed': seed, 'events': [], 'exception': None, 'final_frames': {},
              'setup_finished': False, 'phase': 'setup', 'task_success': None,
              'started_at_unix': execution_started,
              'renderer': 'rasterization_fallback' if os.getenv('RT_FALLBACK') == '1' else 'ray_tracing',
              'render_backend': os.getenv('ROBOTWIN_RENDERER', 'unknown'),
              'vulkan_icd': os.getenv('VK_ICD_FILENAMES')}
    record['plan_failure_index'] = None
    env = None
    try:
        import numpy as np
        import torch
        install_rt_fallback()
        from envs.utils import ArmTag
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with mplib_planner_fallback(), relocated_planner_configs(folder):
            cls = getattr(importlib.import_module('envs.' + task_name), task_name)
            env = cls()
            env.setup_demo(now_ep_num=0, seed=seed, **configuration(task_name, folder))
        record['setup_finished_at_unix'] = time.time()
        record['initial_frames'] = capture(env, folder, 'initial')
        record['task_success_initial'] = simulator_success(env)
        record['setup_finished'] = True
        record['phase'] = 'policy'
        record['planner_backend'] = os.getenv('ROBOTWIN_PLANNER', 'curobo')
        if candidate_factory is not None and not probe:
            code = candidate_factory([folder / record['initial_frames'][key] for key in CAMERAS])
            checked_policy(code, folder, 'before_execution')
        fn = None if probe else parse_function(code)
        # Interpret the tiny AST instead of exec: no generated Python can inspect env.
        def evaluate(node):
            return evaluate_action(env, task_name, node, ArmTag)
        for index, statement in enumerate([] if probe else fn.body):
            action_started = time.time()
            event = {'index': index, 'action': ast.unparse(statement), 'before': {}, 'after': {},
                     'started_at_unix': action_started}
            record['events'].append(event)
            event['before'] = capture(env, folder, f'action_{index:03d}_before')
            outcome = None
            try:
                outcome = evaluate(statement.value)
            finally:
                event['after'] = capture(env, folder, f'action_{index:03d}_after')
                event['finished_at_unix'] = time.time()
                event['elapsed_seconds'] = round(event['finished_at_unix'] - action_started, 4)
                # env.move() returns False once a planner request has been rejected, and every
                # later call is then a silent no-op (envs/_base_task.py:981). Record it so a
                # "policy that never executed" cannot be mistaken for a policy that failed.
                event['move_returned'] = outcome if isinstance(outcome, bool) else None
                event['plan_success'] = bool(getattr(env, 'plan_success', True))
                note_plan_failure(record, index, event['plan_success'])
        record['phase'] = 'final_capture'
        record['final_frames'] = capture(env, folder, 'final')
        record['task_success'] = simulator_success(env)
        record['executed_action_count'] = sum(
            event.get('plan_success') is not False for event in record['events']
        )
    except Exception as exc:
        # Operator log stays local and is never passed to either model.
        traceback.print_exc()
        record['failure_category'] = 'policy_execution' if record['setup_finished'] else 'environment_setup'
        # Exclude source/locals from official internals, which can contain hidden state.
        record['exception'] = {'type': type(exc).__name__, 'message': sanitized_exception_message(exc),
                               'traceback': '\n'.join(f'{Path(f.filename).name}:{f.lineno} in {f.name}' for f in traceback.extract_tb(exc.__traceback__))}
        if record['events']:
            record['exception']['statement_index'] = record['events'][-1]['index']
        if env is not None:
            try:
                record['final_frames'] = capture(env, folder, 'failure')
            except Exception as camera_error:
                record['capture_error_type'] = type(camera_error).__name__
    finally:
        record['finished_at_unix'] = time.time()
        record['elapsed_seconds'] = round(record['finished_at_unix'] - execution_started, 4)
        if env is not None:
            try:
                env.close_env()
            except Exception as cleanup_error:
                record['cleanup_error_type'] = type(cleanup_error).__name__
    record['failure_category'] = classify_execution(record)
    save(folder / 'execution.json', record)
    return record


def unique_directory(path):
    """Reserve a directory atomically; never delete an interrupted experiment."""
    path = Path(path)
    version = 1
    while True:
        candidate = path if version == 1 else path.with_name(path.name + f'_v{version}')
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            version += 1


def ast_audit(folder, phase, source, status, reason=None):
    if folder is None:
        return
    event = {'phase': phase, 'status': status,
             'code_sha256': hashlib.sha256(source.encode()).hexdigest()}
    if reason:
        event['reason'] = reason
    with (folder / 'ast_checks.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(event, ensure_ascii=False) + '\n')


def checked_policy(source, folder=None, phase='before_execution',
                   allow_safe_skills=True):
    try:
        fn = parse_function(source, allow_safe_skills=allow_safe_skills)
    except Exception as exc:
        ast_audit(folder, phase, source, 'blocked', type(exc).__name__)
        raise
    ast_audit(folder, phase, source, 'passed')
    return fn


def numeric_shape(node):
    """Erase finite numeric values (including their sign), keeping all call structure."""
    class Mask(ast.NodeTransformer):
        def visit_UnaryOp(self, item):
            if isinstance(item.op, (ast.USub, ast.UAdd)) and isinstance(item.operand, ast.Constant) and type(item.operand.value) in (int, float):
                if not math.isfinite(item.operand.value):
                    raise ValueError('Nonfinite numeric parameter')
                return ast.Name(id='__NUMERIC_PARAMETER__', ctx=ast.Load())
            return self.generic_visit(item)
        def visit_Constant(self, item):
            if type(item.value) in (int, float):
                if not math.isfinite(item.value):
                    raise ValueError('Nonfinite numeric parameter')
                return ast.Name(id='__NUMERIC_PARAMETER__', ctx=ast.Load())
            return item
    return ast.dump(Mask().visit(copy.deepcopy(node)), include_attributes=False)


def numeric_values(node):
    """Finite numeric literals of one statement, in source order, sign included."""
    items, skip = [], set()
    for item in ast.walk(node):
        if (isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.USub, ast.UAdd))
                and isinstance(item.operand, ast.Constant) and type(item.operand.value) in (int, float)):
            skip.add(id(item.operand))
            value = -item.operand.value if isinstance(item.op, ast.USub) else item.operand.value
            items.append((getattr(item, 'lineno', 0), getattr(item, 'col_offset', 0), float(value)))
        elif isinstance(item, ast.Constant) and type(item.value) in (int, float) and id(item) not in skip:
            items.append((getattr(item, 'lineno', 0), getattr(item, 'col_offset', 0), float(item.value)))
    items.sort()
    return [value for _, _, value in items]


DELTA_HINT_PATTERN = re.compile(r"\b([xyz])\s*([+-]?)=\s*([0-9]*\.?[0-9]+)")
HINT_STEP_LIMIT = 0.30


def parse_delta_hints(text):
    """Extract ordered axis/sign/magnitude trial deltas such as 'x-=0.12, y+=0.05'."""
    hints, seen = [], set()
    for match in DELTA_HINT_PATTERN.finditer(text or ''):
        magnitude = float(match.group(3))
        if not 0.0 < magnitude <= 1.0:
            continue
        axis = 'xyz'.index(match.group(1))
        if axis in seen:
            continue
        seen.add(axis)
        delta = -magnitude if match.group(2) == '-' else magnitude
        hints.append({'axis': axis, 'axis_name': 'xyz'[axis], 'delta': delta, 'hint': match.group(0)})
    return hints


def parse_delta_hint(text):
    """First trial delta of a diagnosis, or None."""
    hints = parse_delta_hints(text)
    return hints[0] if hints else None


def shift_coordinate(statement, axis, delta):
    """Shift one list coordinate of every move_to_pose call inside a statement."""
    node = copy.deepcopy(statement)
    changes = []
    for call in ast.walk(node):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == 'move_to_pose'):
            continue
        if len(call.args) < 2 or not isinstance(call.args[1], (ast.List, ast.Tuple)):
            continue
        values = call.args[1].elts
        if len(values) < 3:
            continue
        item = values[axis]
        value = None
        if isinstance(item, ast.Constant) and type(item.value) in (int, float):
            value = float(item.value)
        elif (isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.USub, ast.UAdd))
              and isinstance(item.operand, ast.Constant) and type(item.operand.value) in (int, float)):
            value = -item.operand.value if isinstance(item.op, ast.USub) else item.operand.value
            value = float(value)
        if value is None:
            continue
        new_value = round(value + delta, 4)
        if axis == 2 and new_value < 0.02:
            continue
        if axis != 2 and abs(new_value) > 1.0:
            continue
        values[axis] = ast.Constant(value=new_value)
        changes.append((value, new_value))
    return node, changes


def hint_repair(fn, required_index, diagnosis, history):
    """Deterministic numeric patch that applies the visual trial deltas to the localized statement."""
    if required_index is None or os.getenv('B3_HINT_REPAIR', '1') != '1':
        return None
    hints = parse_delta_hints(diagnosis.get('suggested_repair'))
    if not hints:
        return None
    dominant = max(hints, key=lambda item: abs(item['delta']))['axis']
    node, applied, changes = fn.body[required_index], [], []
    for hint in hints:
        repeats = sum(1 for entry in history if entry.get('axis') == hint['axis'])
        delta = hint['delta'] * ((1.0 + 0.5 * repeats) if hint['axis'] == dominant else 1.0)
        delta = max(-HINT_STEP_LIMIT, min(HINT_STEP_LIMIT, delta))
        shifted, moved = shift_coordinate(node, hint['axis'], delta)
        if not moved:
            continue
        node = shifted
        changes.extend(moved)
        applied.append({'axis': hint['axis'], 'axis_name': hint['axis_name'],
                        'hint': hint['hint'], 'delta': round(delta, 4)})
    if not applied:
        return None
    return {'statement_index': required_index, 'replacement': ast.unparse(node),
            'source': 'delta_hint', 'axis': dominant,
            'axis_name': next(item['axis_name'] for item in applied if item['axis'] == dominant),
            'applied_deltas': applied, 'applied_delta': applied[0]['delta'],
            'coordinate_changes': changes}


def resolve_repair_target(fn, diagnosis):
    index = diagnosis.get('action_index')
    if type(index) is not int or not 0 <= index < len(fn.body):
        raise ValueError('Invalid failure action index')
    def controls(statement, name):
        return [node for node in ast.walk(statement) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == name]
    def arm(call):
        value = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == 'arm_tag'), None)
        return ast.dump(value) if value is not None else None
    closing = controls(fn.body[index], 'close_gripper')
    if closing:
        for target in range(index-1, -1, -1):
            if any(arm(move) == arm(closing[0]) for move in controls(fn.body[target], 'move_to_pose')):
                return {'failure_action_index': index, 'repair_target_index': target,
                        'relation': 'preceding_same_arm_move_to_pose'}
        raise ValueError('No preceding same-arm move_to_pose for failed gripper action')
    return {'failure_action_index': index, 'repair_target_index': index, 'relation': 'same_action'}


def resolve_dependent_release_target(fn, failure_index, status):
    """Map a downstream place/execution failure to the nearest unintended release."""
    if status not in {'misaligned', 'slip', 'execution_not_performed'}:
        return None
    failure = ast.unparse(fn.body[failure_index])
    if 'safe_place' not in failure:
        return None
    for target in range(failure_index - 1, -1, -1):
        action = ast.unparse(fn.body[target])
        if 'open_gripper' in action:
            return {
                'failure_action_index': failure_index,
                'repair_target_index': target,
                'relation': 'preceding_unintended_release',
            }
    return None


def typed_safe_grasp_repair(statement, task_name):
    """Replace one low-level alignment/gripper statement with an opaque safe skill."""
    if task_name != 'pick_dual_bottles':
        return None
    tree = ast.parse(ast.unparse(statement), mode='eval')
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    if any(call.func.attr == 'safe_grasp' for call in calls):
        return None

    def arm_of(call):
        value = (call.args[0] if call.args else
                 next((item.value for item in call.keywords if item.arg == 'arm_tag'), None))
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == 'ArmTag' and len(value.args) == 1
                and isinstance(value.args[0], ast.Constant)
                and value.args[0].value in {'left', 'right'}):
            return value.args[0].value
        return None

    focused = [call for call in calls if call.func.attr == 'close_gripper']
    if not focused:
        focused = [call for call in calls if call.func.attr == 'move_to_pose']
    arms = sorted({arm for call in focused if (arm := arm_of(call))})
    if not arms:
        return None
    values = []
    for arm in arms:
        object_name = arm + '_bottle'
        values.append(
            f'self.safe_grasp(ArmTag("{arm}"), "{object_name}")'
        )
    replacement = 'self.move(' + ', '.join(values) + ')'
    return {
        'replacement': replacement,
        'source': 'safe_skill_retrieval',
        'axis': None,
        'applied_delta': None,
    }


def typed_gripper_state_repair(statement, task_name, diagnosis_status):
    """Repair an unintended release by closing the same gripper arms."""
    if (task_name != 'pick_dual_bottles'
            or diagnosis_status not in {'misaligned', 'slip', 'execution_not_performed'}):
        return None
    tree = ast.parse(ast.unparse(statement), mode='eval')
    changed = False
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == 'self' and node.attr == 'open_gripper'):
            node.attr = 'close_gripper'
            changed = True
    if not changed:
        return None
    return {
        'replacement': 'self.move(' + ', '.join(
            ast.unparse(value) for value in tree.body.args
        ) + ')',
        'source': 'typed_gripper_state_repair',
        'axis': None,
        'applied_delta': None,
    }


def targeted_repair(code, feedback, audit_folder=None, allow_structure=False):
    fn = checked_policy(code, audit_folder, 'repair_input')
    diagnosis = feedback.get('diagnosis', {})
    if allow_structure and type(diagnosis.get('action_index')) is int:
        failure_index = diagnosis['action_index']
        mapping = resolve_dependent_release_target(
            fn, failure_index, diagnosis.get('status', 'unknown')
        ) or {
            'failure_action_index': failure_index,
            'repair_target_index': failure_index,
            'relation': 'same_failed_action',
        }
    else:
        mapping = resolve_repair_target(fn, diagnosis) if diagnosis.get('action_index') is not None else None
    required_index = mapping['repair_target_index'] if mapping else None
    if audit_folder and mapping:
        save(audit_folder / 'repair_target.json', mapping)
    if required_index is None and isinstance(feedback.get('exception'), dict):
        required_index = feedback['exception'].get('statement_index')
    diagnosis_status = diagnosis.get('status', 'unknown')
    ablate_api_cot = os.getenv('ABLATE_API_COT', '0') == '1'
    candidates = [] if ablate_api_cot else candidates_for_failure(
        diagnosis_status, include_structural=allow_structure
    )
    if allow_structure and ablate_api_cot:
        system = (
            'You may replace exactly one complete self.move(...) statement using any '
            'whitelisted RobotWin API. No retrieved candidate list or CoT guidance is '
            'provided. Do not access actor handles, functional points, poses, truth, or '
            'environment state. Return ONLY JSON with statement_index and replacement.'
        )
    elif allow_structure:
        system = (
            '你只允许替换一个完整的 self.move(...) 动作语句。只能使用给出的 API 候选，'
            '不得新增、删除或移动其他语句，不得读取 actor、函数点、位姿、成功真值或环境状态。'
            '优先保留未失败的语句和动作块。replacement 必须是完整的一条 self.move(...) 语句。'
            'Return ONLY JSON with statement_index and replacement. '
            'If no safe local replacement is possible, return '
            '{"cannot_repair": "no_safe_local_replacement"}.'
        )
    else:
        system = (
            '你只允许修改一个动作里的有限数值参数（坐标、夹角、距离）。'
            '严禁修改函数调用结构：不得增加或删除调用层级、参数、括号所表示的结构、ArmTag，'
            '不得改变函数名、关键字名、字符串、布尔值或其他动作。只准调整现有数值！'
            '你可以参考视觉诊断中的数值建议（如 z-=0.02），修改指定 move_to_pose 的坐标。'
            '失败夹爪动作与上游位姿修复动作的索引可能不同，只能修改程序指定的 repair_target_index。'
            '建议是待验证的试探，不是测得的物体坐标。'
            'Return ONLY JSON with statement_index and replacement (one self.move statement). '
            'If the failure requires structural repair, return {"cannot_repair": "structure_required"}.'
        )
    current_values = numeric_values(fn.body[required_index]) if required_index is not None else []
    history = feedback.get('patch_history') or []
    system += (' 当前目标语句的数值参数按源码顺序为 ' + json.dumps(current_values) + '，仅供你判断坐标量级，不要把这些数值原样返回。'
               'replacement 字段必须是完整的一条 self.move(...) 语句字符串，绝不能是数值列表或数组。'
               '已尝试的补丁历史（同一语句的 before/after）：' + json.dumps(history, ensure_ascii=False)[:700] + '。'
               '若历史显示同一语句最近两次都在同一坐标轴上调整且任务仍失败，禁止重复同一轴的同一方向；'
               '必须改另一个轴或改用不同数量级，并在 replacement 中体现。'
               '物理约束：z 不得低于 0.02（桌面高度），x 与 y 的绝对值不得超过 1.0。')
    system += (' API候选（按诊断类型检索）：' + json.dumps(candidates, ensure_ascii=False)
               + '。' + safe_alias_documentation(feedback.get('task', '')))
    prompt = ('API:\n' + api_documentation() + '\nCode:\n' + code +
              '\nFeedback:\n' + json.dumps(dict(feedback, repair_target=mapping), ensure_ascii=False) +
              '\nRequired statement_index: ' + str(required_index))
    model_messages = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': prompt},
    ]

    def save_repair_input(dispatch):
        if audit_folder is None:
            return
        save(audit_folder / 'repair_input.json', {
            'dispatch': dispatch,
            'response_format': (
                {'type': 'json_object'} if dispatch == 'model' else None
            ),
            'request': request_settings(
                'OPENAI', 'OPENAI_REPAIR_MAX_TOKENS', 2048
            ),
            'messages': audited_messages(model_messages),
            'repair_target': mapping,
            'api_candidates': candidates,
        })

    save_repair_input('pending')
    candidate = code
    patch = {}
    hinted = None if allow_structure else hint_repair(
        fn, required_index, diagnosis, history
    )
    try:
        typed = None
        if allow_structure and required_index is not None and not ablate_api_cot:
            typed = typed_gripper_state_repair(
                fn.body[required_index],
                feedback.get('task', ''),
                diagnosis_status,
            )
            if typed is None:
                typed = typed_safe_grasp_repair(
                    fn.body[required_index], feedback.get('task', '')
                )
        if typed:
            patch = {'statement_index': required_index, **typed}
            save_repair_input('deterministic_typed_repair')
            ast_audit(
                audit_folder, 'safe_skill_retrieval',
                typed['replacement'], 'applied',
                'failure-conditioned opaque skill replacement',
            )
        elif hinted:
            patch = hinted
            save_repair_input('deterministic_numeric_hint')
            ast_audit(audit_folder, 'delta_hint', hinted['replacement'], 'applied',
                      json.dumps({'axis': hinted['axis_name'], 'delta': hinted['applied_delta']}))
        else:
            save_repair_input('model')
            raw_response = structured_call(
                model_messages,
                vision=False,
                token_env='OPENAI_REPAIR_MAX_TOKENS',
                default=2048,
            )
            if audit_folder is not None:
                (audit_folder / 'repair_response.txt').write_text(
                    raw_response, encoding='utf-8'
                )
            patch = json_reply(raw_response)
        if not isinstance(patch, dict) or patch.get('cannot_repair'):
            raise ValueError('Parameter-only repair cannot resolve this failure')
        index = patch['statement_index']
        if type(index) is not int or not 0 <= index < len(fn.body):
            raise ValueError('Invalid repair index')
        if required_index is not None and index != required_index:
            raise ValueError('Patch index differs from localized action')
        if not isinstance(patch.get('replacement'), str):
            raise ValueError('Repair replacement must be one self.move statement string')
        replacement = parse_function('def play_once(self):\n' + textwrap.indent(patch['replacement'], '    '))
        if len(replacement.body) != 1:
            raise ValueError('Repair must replace exactly one statement')
        candidate_fn = copy.deepcopy(fn)
        candidate_fn.body[index] = replacement.body[0]
        candidate = ast.unparse(candidate_fn) + '\n'
        if audit_folder:
            (audit_folder / 'candidate_policy.py').write_text(candidate)
        checked_policy(candidate, audit_folder, 'candidate_syntax_and_whitelist')
        if not allow_structure and numeric_shape(fn) != numeric_shape(candidate_fn):
            raise ValueError('Numeric-only AST lock rejected a call/ArmTag/argument structure change')
        if ast.dump(fn) == ast.dump(candidate_fn):
            raise ValueError('No policy parameter or action changed')
        audit_phase = 'typed_local_structure_lock' if allow_structure else 'numeric_structure_lock'
        ast_audit(audit_folder, audit_phase, candidate, 'passed')
        if audit_folder:
            save(audit_folder / 'patch_audit.json', {'status': 'accepted', 'statement_index': index,
                 'action_index': diagnosis.get('action_index'), 'numeric_only': not allow_structure,
                 'typed_local_patch': bool(allow_structure),
                 'repair_target_index': required_index, 'target_mapping': mapping, 'mapping_verified': mapping is not None,
                 'patch_source': patch.get('source', 'model'), 'axis': patch.get('axis_name'),
                 'applied_delta': patch.get('applied_delta'),
                 'api_candidates': candidates,
                 'ablations': {'api_candidates_cot': ablate_api_cot},
                 'locate_status': type(diagnosis.get('action_index')) is int and diagnosis.get('status') != 'unknown' and required_index == index})
        return candidate, patch
    except Exception as exc:
        ast_audit(audit_folder, 'typed_local_structure_lock' if allow_structure else 'numeric_structure_lock',
                  candidate, 'blocked', str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
        if audit_folder:
            save(audit_folder / 'rejected_patch.json', patch)
            save(audit_folder / 'patch_audit.json', {'status': 'rejected', 'locate_status': False,
                 'reason': str(exc) if isinstance(exc, ValueError) else type(exc).__name__})
        raise


def generate_initial_policy(task_name, description, seed, folder, allow_safe_skills=False):
    """Generate from task text, initial RGB, and the fixed API boundary."""
    observation_dir = folder / 'initial_observation'
    observation_dir.mkdir(exist_ok=False)
    observation = execute(task_name, '', seed, observation_dir, probe=True)
    if not observation['setup_finished'] or not observation.get('initial_frames'):
        raise RuntimeError('Initial observation failed; policy generation was not performed')

    prompt = (
        'Generate ONLY def play_once(self). Use 1..40 straight-line self.move calls, '
        'literal arguments and ArmTag("left"/"right"). No imports, assignments, queries, '
        'actor handles, ground truth, filesystem, success checks, or loops. '
        'The attached head/wrist images are the ONLY initial observation. '
        'They do not provide calibrated object coordinates. '
        + ('Prefer the opaque semantic skills listed below. ' if allow_safe_skills
           else 'Use low-level API only; semantic skills are intentionally withheld. ')
        + '\nTask: ' + description
        + ('\nSemantic aliases:\n' + safe_alias_documentation(task_name)
           if allow_safe_skills else '')
        + '\nStart with exactly def play_once(self): and finish within 8 moves. '
          'Do not repeat identical moves. Omit imports and class wrappers.'
        + '\nFiltered API:\n' + api_documentation(include_safe=allow_safe_skills)
    )
    if allow_safe_skills and task_name == 'pick_dual_bottles':
        prompt += (
            '\nPreferred safe sequence for this task: grasp both bottles with safe_grasp, '
            'lift both with move_by_displacement(z=0.1), then place each with safe_place. '
            'Do not use raw move_to_pose for the task targets.'
        )
    content = [{'type': 'text', 'text': prompt}]
    for _, name in list(observation['initial_frames'].items())[:2]:
        content.append(image_part(observation_dir / name))
    messages = [{'role': 'user', 'content': content}]
    stats = validate_vlm_messages(messages)
    save(folder / 'generation_input.json', {
        'task': task_name,
        'description': description,
        'initial_frames': observation['initial_frames'],
        'safe_skills_in_initial_generation': bool(allow_safe_skills),
        'prompt': prompt,
        'request': request_settings(
            'VLM', 'VLM_GENERATION_MAX_TOKENS', 4096
        ),
        'messages': audited_messages(
            messages,
            image_files=[
                observation_dir / name
                for name in list(observation['initial_frames'].values())[:2]
            ],
        ),
        **stats,
    })
    budget = int(os.getenv('VLM_GENERATION_MAX_TOKENS', '4096'))
    response = official_call(
        messages,
        vision=True,
        max_tokens=budget,
        _budget_name='VLM_GENERATION_MAX_TOKENS',
    )
    (folder / 'generation_response.txt').write_text(response, encoding='utf-8')
    return canonical(
        response, folder, allow_safe_skills=allow_safe_skills
    )


def main():
    global API_LOG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='pick_dual_bottles')
    parser.add_argument('--description')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', choices=MODES, default='B1')
    parser.add_argument(
        '--repairs', type=int, default=2,
        help='Total trial budget K including the initial attempt; max repairs is K-1',
    )
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--result-path', type=Path, help='Write actual selected output directory to a JSON pointer inside outputs')
    parser.add_argument('--resume-run', type=Path, help='Continue latest recorded attempt, reusing execution and cached diagnoses')
    parser.add_argument('--execute-only', action='store_true', help='Replay --code without model requests or visual scoring')
    parser.add_argument('--visual-eval', action='store_true',
                        help='Also request a VLM final judgement; truth remains simulator check_success')
    parser.add_argument('--safe-skills', action='store_true',
                        help='Expose opaque safe_grasp/safe_place during initial generation')
    parser.add_argument('--preflight-only', action='store_true', help='Initialize environment and save RGB without policy execution or API calls')
    parser.add_argument('--code', type=Path, help='Execute existing validated play_once file')
    args = parser.parse_args()
    if args.mode == 'LiftMotion' and (args.task != 'pick_dual_bottles' or not args.code
                                      or any(os.getenv(k) == '1' for k in (
                                          'ABLATE_VISION', 'ABLATE_AFTER_ONLY', 'ABLATE_LOCATE',
                                          'ABLATE_API_COT'))):
        parser.error('LiftMotion requires a shared dual-bottle candidate and both RGB views')
    if args.execute_only and not args.code:
        parser.error('--execute-only requires --code')
    if not args.task.isidentifier() or args.repairs < 1:
        parser.error('Invalid task / attempt budget; K must be at least 1')
    from datetime import datetime
    start_attempt = 0
    if args.resume_run:
        if args.code or args.preflight_only or args.execute_only or args.run_name:
            parser.error('--resume-run cannot be combined with code/preflight/execute-only/run-name')
        folder = args.resume_run.resolve()
        if not folder.is_relative_to(OUTPUTS) or not (folder / 'run.json').is_file():
            parser.error('resume-run must be an existing run inside outputs')
        manifest = json.loads((folder / 'run.json').read_text())
        if manifest['mode'] != 'B3' or not manifest['attempts']:
            parser.error('Resume currently supports B3 runs with recorded attempts')
        extendable = manifest.get('stop_reason') in {'No visually supported numeric repair target', 'Backtracking budget exhausted', 'Backtracking found no explicit failure'}
        if manifest['status'] not in {'blocked', 'running'} and not (manifest['status'] == 'completed' and extendable):
            parser.error('Only interrupted or localization-exhausted B3 runs can be resumed')
        start_attempt = len(manifest['attempts']) - 1
        if args.repairs < start_attempt + 1:
            parser.error('attempt budget K cannot be below existing attempts')
        args.task, args.description, args.seed, args.mode = (manifest['task'], manifest['description'], manifest['seed'], manifest['mode'])
        save(folder / ('resume_snapshot_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'), manifest)
        manifest.pop('blocker', None)
        manifest.pop('stop_reason', None)
        manifest['repair_protocol'] = 'numeric_only_single_pair_backtrack_v6'
        manifest['status'] = 'running'
    else:
        if not args.description:
            parser.error('--description is required for a new run')
        name = args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        if Path(name).name != name or name in {'.', '..'}:
            parser.error('run-name must be a simple directory name')
        folder = unique_directory(OUTPUTS / name)
        manifest = {'task': args.task, 'description': args.description, 'seed': args.seed,
                    'mode': args.mode,
                    'metric': 'simulator check_success; hidden from diagnosis feedback',
                    'safe_skills_in_initial_generation': bool(args.safe_skills),
                    'max_attempts': args.repairs,
                    'max_repairs': args.repairs - 1,
                    'Success@1': None, 'attempts': [], 'status': 'running',
                    'repair_protocol': (
                        'lift_motion_v1' if args.mode == 'LiftMotion' else
                        'typed_local_' + diagnostic_protocol(True, args.mode)
                        if uses_structured_evidence(args.mode) else
                        'typed_local_raw_visual_feedback_v1'
                        if args.mode == 'B3T' else
                        'numeric_only_single_pair_backtrack_v6'
                    )}
    manifest['ablation'] = {name: os.getenv(name) for name in (
        'ABLATE_VISION', 'ABLATE_LOCATE', 'ABLATE_AFTER_ONLY',
        'ABLATE_API_COT', 'ABLATE_PROGRESS', 'CV_COMPACT_DIAG',
    )
                            if os.getenv(name)}
    if args.result_path:
        pointer = args.result_path.resolve()
        if not pointer.is_relative_to(OUTPUTS):
            parser.error('result-path must be inside outputs')
        save(pointer, {'directory': str(folder)})
    API_LOG = folder / 'api_calls.jsonl'
    save(folder / 'run.json', manifest)
    # Route runtime caches and all runner outputs into the authorized output directory.
    for var, child in [('XDG_CACHE_HOME', 'cache'), ('TORCH_HOME', 'torch'), ('TMPDIR', 'tmp'), ('MPLCONFIGDIR', 'matplotlib'), ('TORCH_EXTENSIONS_DIR', 'torch_extensions'), ('CUDA_CACHE_PATH', 'cuda_cache')]:
        (folder / child).mkdir(exist_ok=True)
        os.environ[var] = str(folder / child)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.code:
        args.code = args.code.resolve()
    os.chdir(ROOT)  # official assets are resolved relative to repository root
    try:
        if args.preflight_only:
            probe_dir = folder / 'preflight'
            probe_dir.mkdir()
            with (probe_dir / 'runtime.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                record = execute(args.task, '', args.seed, probe_dir, probe=True)
            manifest['status'] = 'preflight_passed' if not record['exception'] and record['final_frames'] else 'blocked'
            manifest['preflight'] = {'directory': 'preflight', 'setup_finished': record['setup_finished']}
            if manifest['status'] == 'blocked':
                manifest['blocker'] = {'type': record['exception']['type'] if record['exception'] else 'MissingRGB', 'message': 'Environment preflight failed; see preflight/runtime.log (operator only).'}
            save(folder / 'run.json', manifest)
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            print('Outputs:', folder)
            return 0 if manifest['status'] == 'preflight_passed' else 2
        if args.resume_run:
            code = canonical((folder / manifest['attempts'][-1]['directory'] / 'policy.py').read_text(), folder)
        elif args.code:
            code = canonical(args.code.resolve().read_text(), folder)
        else:
            try:
                code = generate_initial_policy(
                    args.task, args.description, args.seed, folder,
                    allow_safe_skills=args.safe_skills,
                )
            except (SyntaxError, ValueError) as exc:
                if not (folder / 'generation_response.txt').exists() and not isinstance(exc, OutputTruncatedError):
                    raise
                rejected = folder / 'attempt_00'
                rejected.mkdir()
                save(rejected / 'execution.json', {
                    'phase': 'source_validation', 'events': [], 'task_success': False,
                    'failure_category': 'invalid_candidate', 'error_type': type(exc).__name__,
                })
                manifest['attempts'].append({
                    'directory': rejected.name, 'success': 0, 'failure_category': 'invalid_candidate',
                })
                manifest.update(status='completed', stop_reason='Initial candidate rejected by AST or truncated')
                manifest['Success@1'] = 0
                return 0
        checked_policy(
            code, folder, 'initial_policy',
            allow_safe_skills=args.safe_skills or bool(args.code) or bool(args.resume_run),
        )
        patch_history = []
        stop_attempt = 1 if args.mode == 'B1' else args.repairs
        for attempt in range(start_attempt, stop_attempt):
            attempt_dir = folder / f'attempt_{attempt:02d}'
            reuse_execution = bool(args.resume_run and attempt == start_attempt)
            if reuse_execution:
                attempt_dir = folder / manifest['attempts'][-1]['directory']
                record = json.loads((attempt_dir / 'execution.json').read_text())
            else:
                attempt_dir = unique_directory(attempt_dir)
                (attempt_dir / 'policy.py').write_text(code)
                with (attempt_dir / 'runtime.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    record = execute(args.task, code, args.seed, attempt_dir)
            if not record['setup_finished']:
                manifest['attempts'].append({'directory': attempt_dir.name, 'success': None, 'failure_category': 'environment_setup'})
                manifest['status'] = 'blocked'
                manifest['blocker'] = {'type': record['exception']['type'] if record['exception'] else 'MissingRGB', 'message': 'Environment setup failed; policy was not evaluated. See runtime.log (operator only).'}
                break
            if not reuse_execution:
                manifest['attempts'].append({
                    'directory': attempt_dir.name,
                    'success': 0 if record['exception'] else None,
                    'failure_category': record.get('failure_category'),
                    'plan_failure_index': record.get('plan_failure_index'),
                })
            if attempt == 0 and record['exception']:
                manifest['Success@1'] = 0
            save(folder / 'run.json', manifest)
            if args.execute_only:
                manifest['evaluation_skipped'] = True
                break
            task_success = record.get('task_success')
            score = (0 if record.get('exception') else
                     None if type(task_success) is not bool else int(task_success))
            evaluation = {
                'completed': task_success,
                'source': 'simulator_check_success',
                'evidence': 'Operator-only task truth; not used as diagnosis input.',
            }
            if args.visual_eval and record.get('final_frames') and not record.get('exception'):
                visual = visual_score(args.description, record['final_frames'], attempt_dir)
                save(attempt_dir / 'visual_evaluation.json', visual)
                evaluation['visual_estimate'] = visual
                evaluation['visual_agreement'] = (
                    None if visual.get('completed') is None
                    else visual.get('completed') == task_success
                )
            save(attempt_dir / 'evaluation.json', evaluation)
            manifest['attempts'][-1]['success'] = score
            manifest['attempts'][-1]['failure_category'] = record.get('failure_category')
            manifest['attempts'][-1]['plan_failure_index'] = record.get('plan_failure_index')
            if attempt == 0:
                manifest['Success@1'] = score
            save(folder / 'run.json', manifest)
            if args.mode == 'B1' or score == 1 or attempt + 1 >= args.repairs:
                break
            if record.get('plan_failure_index') is not None:
                manifest.setdefault('gate_observations', []).append({
                    'attempt': attempt,
                    'action_index': record['plan_failure_index'],
                    'observed_at': record.get('finished_at_unix'),
                })
                # B2 has no visual root-cause channel and stops on a silent gate.
                # B3/Ours may still use the preceding action evidence to explain
                # why the failed action could not run, then repair or stop after
                # the normal diagnosis/retry path.
                if args.mode == 'B2':
                    manifest['stop_reason'] = 'Execution gate: action was not performed'
                    break
            if args.mode == 'LiftMotion':
                from cv_homework.lift_motion import diagnose_lift
                diagnosis = diagnose_lift(record['events'], attempt_dir)
                feedback = dict(task=args.task, task_description=args.description,
                                protocol='lift_motion_v1', diagnosis=diagnosis, patch_history=patch_history)
                save(attempt_dir / 'diagnosis.json', feedback)
                if diagnosis['action_index'] is None:
                    manifest['stop_reason'] = 'No actionable dual-bottle lift evidence'
                    break
            elif args.mode == 'B2':
                if not record['exception']:
                    break  # Pure exception baseline cannot repair silent failures.
                feedback = {'task': args.task, 'task_description': args.description,
                            'exception': record['exception'],
                            'patch_history': patch_history}
            else:
                structured = uses_structured_evidence(args.mode)
                protocol = diagnostic_protocol(structured, args.mode)
                diagnostic_path = attempt_dir / 'diagnosis.json'
                saved = json.loads(diagnostic_path.read_text()) if reuse_execution and diagnostic_path.exists() else {}
                if saved and saved.get('protocol') != protocol:
                    save(attempt_dir / ('diagnosis_previous_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'), saved)
                try:
                    if os.getenv('ABLATE_LOCATE', '0') == '1':
                        diagnosis = fixed_location_diagnosis(code)
                        save(attempt_dir / 'backtracking.json', {
                            'protocol': protocol, 'anchor': 'ablation_fixed_last', 'budget': 0,
                            'candidates': 1, 'steps': [], 'outcome': 'ablation_fixed_target',
                            'selected_action_index': diagnosis['action_index']})
                    else:
                        diagnosis = backtrack_diagnose(
                            args.description, record['events'], attempt_dir,
                            structured=structured, mode=args.mode,
                        )
                except Exception as diagnosis_exc:
                    save(attempt_dir / 'diagnosis_failure.json', {
                        'attempt': attempt,
                        'type': type(diagnosis_exc).__name__,
                        'message': (
                            str(diagnosis_exc)
                            if isinstance(diagnosis_exc, (ValueError, ImportError))
                            else 'diagnosis request failed'
                        ),
                        'trial_budget_consumed': True,
                    })
                    manifest['stop_reason'] = 'Diagnosis unavailable or invalid'
                    break
                feedback = {'task': args.task,
                            'task_description': args.description, 'protocol': protocol,
                            'diagnosis': diagnosis, 'exception': record['exception'],
                            'patch_history': patch_history}
                save(diagnostic_path, feedback)
                if diagnosis['action_index'] is None:
                    outcome = json.loads((attempt_dir/'backtracking.json').read_text())['outcome']
                    manifest['stop_reason'] = 'Backtracking budget exhausted' if outcome == 'budget_exhausted' else 'Backtracking found no explicit failure'
                    break
            try:
                repaired, patch = targeted_repair(
                    code,
                    feedback,
                    audit_folder=attempt_dir,
                    allow_structure=allows_typed_repair(args.mode),
                )
            except Exception as repair_exc:
                save(attempt_dir / 'repair_failure.json', {
                    'attempt': attempt,
                    'type': type(repair_exc).__name__,
                    'message': (
                        str(repair_exc)
                        if isinstance(repair_exc, (ValueError, ImportError))
                        else 'repair request failed'
                    ),
                    'trial_budget_consumed': True,
                })
                manifest['stop_reason'] = 'Repair unavailable or rejected by safety validation'
                break
            save(attempt_dir / 'repair.json', patch)
            (attempt_dir / 'repair.diff').write_text(''.join(difflib.unified_diff(code.splitlines(True), repaired.splitlines(True), fromfile='before.py', tofile='after.py')))
            try:
                old_fn, new_fn = parse_function(code), parse_function(repaired)
                index = patch.get('statement_index')
                if type(index) is int and 0 <= index < len(old_fn.body):
                    patch_history.append({'attempt': attempt, 'statement_index': index,
                                          'axis': patch.get('axis'),
                                          'before': numeric_values(old_fn.body[index]),
                                          'after': numeric_values(new_fn.body[index])})
            except Exception:
                pass
            code = repaired
        if manifest['status'] != 'blocked':
            manifest['status'] = 'completed'
    except Exception as exc:
        manifest['status'] = 'blocked'
        manifest['blocker'] = {'type': type(exc).__name__, 'message': str(exc) if isinstance(exc, (ImportError, ValueError)) else 'Model/configuration request failed; inspect credentials and endpoint without logging secrets.'}
    finally:
        save(folder / 'run.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Outputs:', folder)
    return 0 if manifest['status'] == 'completed' else 2


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    raise SystemExit(main())
