"""Two-camera RGB checks for the dual bottle lift. No simulator imports."""
import ast
import json
from pathlib import Path

import cv2
import numpy as np

from cv_homework.visual_release_probe import green_extent


def wrist_motion(before, after):
    """Median image-relative vertical flow with a forward/backward consistency check."""
    a, b = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in (before, after)]
    if a is None or b is None or a.shape != b.shape:
        return None, 0
    # Mask the fixed finger and uniform table before looking for target features.
    color = cv2.imread(str(before))
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 60) | (a < 125)).astype(np.uint8)
    mask[int(0.81 * a.shape[0]):, :] = 0
    points = cv2.goodFeaturesToTrack(a, 120, 0.005, 6, mask=mask)
    if points is None:
        return None, 0
    tracked, ok, error = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    returned, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, tracked, None)
    residual = np.linalg.norm(returned - points, axis=2)
    keep = ((ok & valid).astype(bool) & (residual < 1.5) & (error < 15)).ravel()
    count = int(keep.sum())
    if count < 3:
        return None, count
    return round(float(np.median((tracked - points)[keep, 0, 1])) / a.shape[0], 4), count


def measure(before, after, folder):
    def frames(camera):
        return [Path(folder) / frame[camera] for frame in (before, after)]

    top, bottom = (green_extent(p) for p in frames('cam_head'))
    rise = None if top is None or bottom is None else round(top - bottom, 4)
    drift, count = wrist_motion(*frames('cam_left_wrist'))
    head = 'unknown'
    if rise is not None:
        if abs(rise) <= 0.025:
            head = 'empty'
        elif rise >= 0.075:
            head = 'following'
    wrist = 'unknown'
    if drift is not None:
        if drift >= 0.10:
            wrist = 'empty'
        elif abs(drift) <= 0.05:
            wrist = 'following'
    # A missing wrist observation cannot veto a visible stationary green bottle.
    fused = head if wrist in ('unknown', head) else 'unknown'
    return dict(fused=fused, head_rise=rise, wrist_drift=drift, tracked=count, head=head, wrist=wrist,
                consensus=head if head == wrist else 'unknown')


def dual_action(action, methods):
    tree = ast.parse(action, mode='eval').body
    if not isinstance(tree, ast.Call) or len(tree.args) != 2:
        return False
    arms = set()
    for call in tree.args:
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return False
        if call.func.attr not in methods or not call.args:
            return False
        tag = call.args[0]
        if not isinstance(tag, ast.Call) or not tag.args or not isinstance(tag.args[0], ast.Constant):
            return False
        arms.add(tag.args[0].value)
        if call.func.attr == 'move_by_displacement':
            values = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            if len(call.args) != 1 or values != {'z': 0.1}:
                return False
    return arms == {'left', 'right'}


def diagnose_lift(events, folder):
    for previous, event in zip(events, events[1:]):
        if not dual_action(previous['action'], {'close_gripper', 'safe_grasp'}):
            continue
        if not dual_action(event['action'], {'move_by_displacement'}):
            continue
        if any(e.get('plan_success') is not True or e.get('move_returned') is not True
               for e in (previous, event)):
            continue
        if not all(camera in frame and (folder / frame[camera]).is_file()
                   for frame in (event['before'], event['after'])
                   for camera in ('cam_head', 'cam_left_wrist')):
            continue
        result = measure(event['before'], event['after'], folder)
        result.update(observed_index=event['index'], grasp_index=previous['index'],
                      before=event['before'], after=event['after'], image_count=4)
        (folder / 'lift_motion.json').write_text(json.dumps(result, indent=2))
        if result['fused'] == 'empty' and dual_action(previous['action'], {'close_gripper'}):
            return dict(action_index=previous['index'], status='grasp_empty',
                        suggested_repair='Use the paired grasp skill before lifting.')
        break
    return dict(action_index=None, status='unknown', suggested_repair='')
