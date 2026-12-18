"""Repair-only observations. Never inspect simulator state or task labels."""

from dataclasses import replace

import cv2
from cv_homework.eval80.common import read

from .effects import blob, review
from .skills import BASE, BELL, DUAL, HAND, STACK, ensure, expand, normalize, parse

ARM = {"Full", "NoGuard", "NoCause"}
GUARD = {"Full", "NoArm", "NoCause"}
CAUSE = {"Full", "NoArm", "NoGuard"}


def swap(task, steps):
    ensure(task in (STACK, BELL), "Fixed arm roles")
    flipped = {"left": "right", "right": "left", "both": "both", "": ""}
    return normalize(
        task,
        [
            " & ".join(replace(o, arm=flipped[o.arm]).text() for o in parse(task, line))
            for line in steps
        ],
    )


def sides(task, path):
    if not path.is_file():
        return {}
    image = cv2.imread(str(path))
    if image is None:
        return {}
    names = {
        STACK: {"red": "red", "green": "green"},
        HAND: {"block": "red"},
        DUAL: {"left_bottle": "red", "right_bottle": "green"},
    }.get(task, {})
    result = {}
    for name, color in names.items():
        box = blob(image, color)
        if box is None:
            result[name] = "unknown"
            continue
        x = float(box[0])
        result[name] = "midline" if abs(x - 0.5) <= 0.08 else ("left" if x < 0.5 else "right")
    if task == BELL:
        from cv_homework.v2_model import circle_side

        result["bell"] = circle_side(path) or "unknown"
    return result


def arm_info(task, side, old, records):
    crossing = []
    stops = []
    for i, line in enumerate(old):
        for op in expand(task, line):
            if (
                BASE.get(op.name, op.name) in ("grasp", "approach")
                and side.get(op.obj) in ("left", "right")
                and side[op.obj] != op.arm
            ):
                crossing.append([i, op.arm, op.obj])
    for row in records:
        j = row["stop"]
        if j is not None:
            stops.append([[o.arm, o.name, o.obj] for o in expand(task, row["steps"][j])])
    return {
        "initial_image_side": side,
        "possible_crossings": crossing,
        "halted_groups": stops,
        "rule": "Image side is uncertain, not reachability. Keep fixed arm roles."
        if task in (HAND, DUAL)
        else "Initial side is a hint only."
        if not old
        else "Initial side is a hint only. Reassign all dependent steps coherently. Optional JSON swap_arms:true flips all arm tags after edits; offsets unchanged.",
    }


def trace(task, steps, rec, rows):
    effects = {}
    for r in rows:
        effects.setdefault(r["step"], []).append(r)
    states = ["unseen"] * len(steps)
    stop = None
    for e in rec.get("events", []):
        i = e["index"]
        if i >= len(states):
            break
        if e.get("move_returned") is False:
            states[i] = "halt"
            stop = i
            break
        if e.get("move_returned") is not True:
            continue
        cues = effects.get(i, [])
        states[i] = "ran"
        if any(x["flag"] for x in cues):
            states[i] = "suspect"
        elif len(cues) == len(expand(task, steps[i])) and all(
            x["confidence"] != "low"
            and any(
                a in ("rise visible", "little apparent shift", "projected aligned with support")
                for a in x["observed"]
            )
            for x in cues
        ):
            states[i] = "supported"
    return {"steps": steps, "states": states, "stop": stop}


def ledger(task, seq, root):
    records = []
    for item in seq:
        d = root / item["folder"]
        if item["steps"] and (d / "execution.json").exists():
            rec = read(d / "execution.json")
            records.append(trace(task, item["steps"], rec, review(task, item["steps"], d, rec)))
    return records


def rollback(records, new):
    # Prefix equality includes both arms, actions and all canonical numeric parameters.
    for row in records:
        i = row["stop"]
        if i is not None and new[: i + 1] == row["steps"][: i + 1]:
            return i
    return None


def causes(task, steps, links, focus):
    if focus is None or not 0 <= focus < len(steps):
        return []
    seen = {focus}
    queue = [focus]
    out = []
    while queue:
        i = queue.pop(0)
        for src, dst, fact in sorted(links, key=lambda t: t[2].startswith("order:")):
            if dst != i or src in seen or src >= i:
                continue
            seen.add(src)
            queue.append(src)
            for o in expand(task, steps[src]):
                if fact.startswith("order:") and o.arm != fact.split(":")[1]:
                    continue
                v = BASE.get(o.name, o.name)
                why = {
                    "grasp": "unstable acquisition",
                    "open_gripper": "premature release",
                    "transport": "transfer pose or path",
                    "place": "support moved",
                    "approach": "approach alignment",
                    "lift": "unstable lift",
                    "retreat": "interference",
                    "close_gripper": "grip quality",
                }.get(v)
                if why:
                    out.append([src, o.arm, why])
    return out[:6]


def augment(task, seq, d, mode, old, log):
    if mode == "Contract":
        return []
    records = ledger(task, seq, d.parent)
    if mode in ARM:
        side = sides(task, d.parent / "observation" / "initial_cam_head.png")
        log["arms"] = arm_info(task, side, old, records)
    if mode in GUARD:
        log["runs"] = [x["states"] for x in records]
        log["guard"] = (
            "Keep supported segments unless causally implicated. ran=effect unknown. Do not repeat a halted prefix; upstream edits allowed."
        )
        log["avoid"] = [x["steps"][x["stop"]] for x in records if x["stop"] is not None]
    if mode in CAUSE and old:
        focus = log.get("motion_stop", log.get("head_RGB_before_after_step"))
        log["upstream_hypotheses"] = causes(task, old, log["links"], focus)
    return records
