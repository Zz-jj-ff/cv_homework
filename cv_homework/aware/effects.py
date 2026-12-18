"""Qualitative visual checks. No simulator state, metric inference or success label."""

import cv2
import numpy as np
from cv_homework.relative_motion import anchors

from .skills import BASE, DUAL, HAND, STACK, expand

EXPECTED = {
    "grasp": "fingers enclose object; confirm coupling on lift",
    "approach": "tool reaches visible pre-contact region",
    "align": "tool moves toward intended alignment",
    "lift": "object rises with tool",
    "transport": "object follows tool toward reference",
    "hover": "object stays held above reference",
    "place": "object reaches support and remains after opening",
    "open_gripper": "released object remains supported",
    "retreat": "tool clears without displacing released object",
    "press": "tool descends toward bell; contact unknown",
    "close_gripper": "fingers converge",
    "wait": "scene stable",
}


def blob(im, c):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    hue = ((h < 10) | (h > 170)) if c == "red" else (h >= 36) & (h <= 90)
    stats = cv2.connectedComponentsWithStats((hue & (s > 85) & (v > 70)).astype("uint8"))[2][1:]
    stats = sorted(stats, key=lambda b: -int(b[4]))
    if not stats or stats[0][4] < 100 or (len(stats) > 1 and stats[1][4] > 0.5 * stats[0][4]):
        return None
    x, y, w, h, _ = stats[0]
    H, W = im.shape[:2]
    return np.array([(x + w / 2) / W, (y + h / 2) / H, w / W, h / H])


def assess(before, after, color, ref, v):
    a, b = blob(before, color), blob(after, color)
    if a is None or b is None:
        return ["unknown: occlusion or ambiguous color"], "low", False
    tags = []
    dx, dy = (b - a)[:2]
    risk = False
    if v == "lift":
        tags.append("rise visible" if dy < -0.025 else "no clear rise")
        risk = dy >= -0.025
    if v in ("lift", "transport", "grasp"):
        u, w = anchors(before, color), anchors(after, color)
        if u is not None and w is not None:
            drift = abs(float(np.diff(w - u)[0]))
            if drift > 0.12:
                tags.append("possible relative slip")
                risk = True
        else:
            tags.append("coupling unknown")
    if v == "grasp":
        H, W = after.shape[:2]
        x, y = int(b[0] * W), int(b[1] * H)
        roi = after[max(0, y - 32) : y + 32]
        dark = np.max(roi, axis=2) < 65
        l, r = int(x - b[2] * W / 2), int(x + b[2] * W / 2)
        edges = []
        for sub, origin in [
            (dark[:, max(0, l - 40) : l], max(0, l - 40)),
            (dark[:, r : r + 40], r),
        ]:
            col = np.where(sub.sum(axis=0) >= 5)[0]
            if len(col):
                edges.append(origin + (col[-1] if not edges else col[0]))
        if len(edges) == 2:
            offset = (x - sum(edges) / 2) / W
            tags.append(
                "object "
                + ("right of" if offset > 0.035 else "left of" if offset < -0.035 else "near")
                + " dark-pair center"
            )
        else:
            tags.append("finger alignment unknown")
    if (
        v in ("place", "transport", "hover", "open_gripper")
        and ref in ("red", "green")
        and ref != color
    ):
        support = blob(after, ref)
        if support is None:
            tags.append("support unknown")
        else:
            off = (b[0] - support[0]) / max(b[2], support[2])
            tags.append(
                "projected "
                + ("left of" if off < -0.45 else "right of" if off > 0.45 else "aligned with")
                + " support"
            )
            risk |= bool(abs(off) > 0.45)
            prev = blob(before, ref)
            if prev is not None and np.linalg.norm(prev[:2] - support[:2]) > 0.06:
                tags.append("support shifted")
                risk = True
    if v in ("retreat", "open_gripper", "wait"):
        shift = np.hypot(dx, dy) > 0.07
        tags.append("object shifted" if shift else "little apparent shift")
        risk |= bool(shift)
    return tags or ["visible; contact unknown"], "medium" if tags else "low", bool(risk)


def review(task, steps, src, rec):
    rows = []
    tracked = {}
    for ev in rec["events"]:
        i = ev["index"]
        paths = [
            src / ev[k]["cam_head"] for k in ("before", "after") if ev.get(k, {}).get("cam_head")
        ]
        if len(paths) != 2 or i >= len(steps):
            break
        a, b = [cv2.imread(str(p)) for p in paths]
        if a is None or b is None:
            break
        for op in expand(task, steps[i]):
            name = op.name if op.name == "hover" else BASE.get(op.name, op.name)
            if op.obj:
                tracked[op.arm] = (op.obj, op.target)
            obj, ref = tracked.get(op.arm, ("", ""))
            color = (
                obj
                if task == STACK
                else "red"
                if task == HAND and obj
                else {"left_bottle": "red", "right_bottle": "green"}.get(obj)
                if task == DUAL
                else None
            )
            if color in ("red", "green"):
                obs, conf, flag = assess(a, b, color, ref, name)
            else:
                change = (cv2.absdiff(a, b).max(2) > 25).mean()
                obs = [
                    "little visible change" if change < 0.008 else "image changed; contact unknown"
                ]
                conf = "low"
                flag = False
            rows.append(
                {
                    "step": i,
                    "arm": op.arm,
                    "object": obj,
                    "expected": EXPECTED.get(name, op.effect),
                    "observed": obs,
                    "confidence": conf,
                    "flag": flag,
                }
            )
        if ev.get("move_returned") is False:
            break
    return rows
