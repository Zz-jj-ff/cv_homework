"""RGB-only probe for premature release, using held-out-from-prompt control labels."""
import argparse
import hashlib
import json
from pathlib import Path



# Reference is the controlled intervention, not a physical contact label.
WINDOWS = {
    'after_only': [3],
    'place_pair': [2, 3],
    'extended_pair': [1, 3],
    'pre_place_pair': [1, 2],
}
PROMPT = (
    'The robot should hold both bottles until placement. Images are ordered in time. '
    'Is there visible evidence of the bottles being released prematurely BEFORE placement? '
    'A normal release during placement is allowed. Use unknown if timing is ambiguous. '
    'Reply with only JSON {"verdict":"yes" or "no" or "unknown"}.'
)


def green_extent(path):
    """Bottom of largest green component, normalized by frame height, or abstain."""
    import cv2
    image = cv2.imread(str(path))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 80, 60), (90, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) == 1:
        return None
    x, y, width, height, area = max(stats[1:], key=lambda row: row[cv2.CC_STAT_AREA])
    if area < mask.size * 0.001:
        return None
    return round(float(y + height) / image.shape[0], 3)


def main():
    from cv_homework import run_agent as agent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--motion', action='store_true', help='Run only the extra green-bottle cue condition')
    args = parser.parse_args()
    if any(Path(n).name != n or n in ('', '.', '..') for n in [args.name, *args.runs]):
        parser.error('Use directory names under outputs')
    root = agent.OUTPUTS / args.name
    root.mkdir()
    rows = []
    seen = set()
    for name in args.runs:
        run = agent.OUTPUTS / name
        manifest = json.loads((run / 'run.json').read_text())
        for attempt in manifest['attempts']:
            source = run / attempt['directory']
            events = json.loads((source / 'execution.json').read_text())['events']
            if len(events) != 4 or 'safe_place' not in events[3]['action']:
                continue
            release = 'open_gripper' in events[2]['action']
            if not release and 'close_gripper' not in events[2]['action']:
                continue
            frames = {i: source / events[i]['after']['cam_head'] for i in (1, 2, 3)}
            fingerprint = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in frames.values())
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            dest = root / name / attempt['directory']
            dest.mkdir(parents=True)
            agent.API_LOG = dest / 'api_calls.jsonl'
            windows = {'pre_place_motion': [1, 2]} if args.motion else WINDOWS
            for window, indices in windows.items():
                phases = {1: 'after lift', 2: 'before placement', 3: 'after placement attempt'}
                timing = ', '.join(phases[i] for i in indices)
                content = [{'type': 'text', 'text': f'Frame timing: {timing}. ' + PROMPT}]
                if args.motion:
                    bottoms = [green_extent(frames[i]) for i in indices]
                    content.append({'type': 'text', 'text': (
                        f'Green object lower edge in image-height units, positive down: {bottoms}. '
                        'None means invisible. A large downward shift before placement with '
                        'the gripper moving away supports early release. Abstain if unclear.'
                    )})
                content.extend(agent.image_part(frames[i]) for i in indices)
                messages = [{'role': 'user', 'content': content}]
                audit = agent.audited_messages(messages, [frames[i] for i in indices])
                agent.save(dest / (window + '_input.json'), {
                    'messages': audit, 'request': agent.request_settings('VLM', 'VLM_DIAG_MAX_TOKENS', 512)})
                raw = agent.structured_call(messages, vision=True, token_env='VLM_DIAG_MAX_TOKENS', default=512)
                (dest / (window + '_output.txt')).write_text(raw)
                try:
                    verdict = agent.json_reply(raw)['verdict']
                    if verdict not in ('yes', 'no', 'unknown'):
                        verdict = 'invalid'
                except (TypeError, KeyError, ValueError):
                    verdict = 'invalid'
                rows.append(dict(seed=manifest['seed'], run=name, attempt=attempt['directory'],
                                 window=window, reference='yes' if release else 'no', verdict=verdict))
                agent.save(root / 'predictions.json', rows)


if __name__ == '__main__':
    main()
