"""RGB-only, image-plane motion evidence. No simulator imports or calibration."""
import cv2
import numpy as np
from cv_homework.lift_motion import wrist_motion


def anchors(image, color):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hue = (h >= 36) & (h <= 90) if color == 'green' else (h < 10) | (h > 170)
    mask = (hue & (s > 70) & (v > 65)).astype('uint8')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    label = 1 + stats[1:, 4].argmax()
    x, y, w, height, area = stats[label]
    if area < 100:
        return None
    # Dark finger candidates on both sides. Exclude central dark bottle body.
    yy, xx = np.indices(h.shape)
    dx = xx - (x + w / 2)
    vicinity = (abs(dx) < w / 2 + 60) & (abs(dx) >= w / 2) & (abs(yy-y) < 95)
    fingers = vicinity & (v < 68) & (s < 95)
    edges = []
    for side in (-1, 1):
        rows = yy[fingers & (side * dx > 0)]
        if rows.size < 16:
            return None
        edges.append(np.percentile(rows, 95))
    return np.array([y + height, np.mean(edges)]) / image.shape[0]


def evidence(folder, event):
    def paths(key):
        return [folder / event[phase][key] for phase in ('before', 'after')]
    head = [cv2.imread(str(p)) for p in paths('cam_head')]
    drift, tracks = wrist_motion(*paths('cam_left_wrist'))
    result = dict(index=event['index'], left_wrist_dy=drift, tracked=tracks)
    for color in ('green', 'red'):
        a, b = [anchors(im, color) for im in head]
        result[color] = None
        if a is not None and b is not None:
            obj, grip = b - a
            result[color] = dict(target_dy=round(float(obj), 4), finger_dy=round(float(grip), 4),
                                 relative_dy=round(float(obj-grip), 4))
    return result


def rank(folder, events):
    rows = []
    for e in events:
        if not all(k in e.get(t, {}) for t in ('before','after') for k in ('cam_head','cam_left_wrist')):
            continue
        row = evidence(folder, e)
        # Large apparent motion during approach is expected. Prioritize transport.
        transport = any(k in e['action'] for k in ('move_by_displacement','safe_place','close_gripper'))
        slip = max([0., row['left_wrist_dy'] or 0.] +
                   [row[c]['relative_dy'] for c in ('green','red') if row[c]])
        row['score'] = slip if transport and e.get('plan_success') else -1.
        rows.append(row)
    return sorted(rows, key=lambda r: (r['score'], r['index']), reverse=True)
