"""Qualitative observations and symbolic workspace overlap only."""

import cv2
from cv_homework.aware import effects
from cv_homework.aware.skills import BASE, DUAL, expand
from cv_homework.eval80.common import read
from cv_homework.lift_motion import wrist_motion

original_review = effects.review


def ownership(image):
    if image is None:
        return {}
    red, green = (effects.blob(image, c) for c in ("red", "green"))
    if red is None or green is None or green[0] - red[0] < 0.1:
        return {}
    return {"left_bottle": "red", "right_bottle": "green"}


def checked(task, steps, src, rec):
    rows = original_review(task, steps, src, rec)
    cache = {}

    def pair(name):
        if name not in cache:
            cache[name] = (
                ownership(cv2.imread(str(src / name))) if name and (src / name).is_file() else {}
            )
        return cache[name]

    for row in rows:
        event = rec["events"][row["step"]]
        tags = row["observed"]
        reason = None
        if event.get("move_returned") is not True:
            reason = "motion incomplete"
        elif task == DUAL:
            names = [
                rec.get("initial_frames", {}).get("cam_head"),
                *[event[t].get("cam_head") for t in ("before", "after")],
            ]
            if any(row["object"] not in pair(n) for n in names):
                reason = "paired color identity uncertain"
        if not reason and "possible relative slip" in tags:
            key = "cam_" + row["arm"] + "_wrist"
            paths = [src / event[t][key] for t in ("before", "after") if event[t].get(key)]
            dy, n = (
                wrist_motion(*paths)
                if len(paths) == 2 and all(p.is_file() for p in paths)
                else (None, 0)
            )
            if n < 5 or dy is None or dy < 0.08:
                reason = "unconfirmed image drift"
        if not reason and any("unknown" in tag for tag in tags) and not row["flag"]:
            row["confidence"] = "low"
        if reason:
            row.update(observed=["unknown: " + reason], flag=False, confidence="low")
    return rows


def workspace(task, steps, focus):
    # Latest tool location is only a symbolic reference. No robot poses or metric thresholds.
    last = {}
    edges = []
    for i, line in enumerate(steps):
        updates = {}
        for op in expand(task, line):
            v = BASE.get(op.name, op.name)
            arm = op.arm
            if not arm or v == "wait":
                continue
            zone = op.target or op.obj
            if v in ("grasp", "approach", "transport", "place") and zone:
                for other, (j, refs, kind) in last.items():
                    if other != arm and zone in refs and (focus is None or i == focus):
                        edges.append(
                            {
                                "producer": j,
                                "consumer": i,
                                "arm": other,
                                "reference": zone,
                                "last_motion": kind,
                            }
                        )
                updates[arm] = (i, {x for x in (op.obj, op.target) if x}, v)
            elif v == "move_to":
                updates[arm] = (i, set(), "absolute")
            elif arm in last:
                _, refs, kind = last[arm]
                if op.name == "retreat_relative" or (
                    v in ("retreat", "align", "move_relative") and (op.p.get("x") or op.p.get("y"))
                ):
                    kind = "lateral clearance unverified"
                elif v in ("retreat", "lift", "move_relative", "align"):
                    kind = "vertical only"
                updates[arm] = (i, refs, kind)
        last.update(updates)
    return edges[-3:]


def refine(task, seq, folder, old, log, records):
    source = next(
        (folder.parent / t["folder"] for t in reversed(seq) if old and t["steps"] == old), None
    )
    if task == DUAL:
        log.pop("arms", None)
    if not source:
        for field in ("runs", "guard", "avoid", "upstream_hypotheses"):
            log.pop(field, None)
        return
    stop = log.get("motion_stop")
    cues = log.get("visual_contract", [])
    reliable = [r for r in cues if r["flag"] and r["confidence"] != "low"]
    if stop is None and not reliable:
        log.pop("upstream_hypotheses", None)
    elif stop is None:
        arms = {r["arm"] for r in reliable}
        log["upstream_hypotheses"] = [
            h
            for h in log.get("upstream_hypotheses", [])
            if h[1] in arms or h[2] in ("premature release", "support moved", "interference")
        ]
    if task == DUAL or any(r["confidence"] == "low" for r in cues):
        log.pop("RGB_heuristics_unconfirmed", None)
        log.pop("image_plane_only", None)
        log["alarm"] = bool(reliable)
        log["caution"] = (
            "Unknown visibility/coupling gives no side or contact diagnosis. Inspect RGB."
        )
    if not any(r["stop"] is not None for r in records):
        log.pop("avoid", None)
        log.pop("guard", None)
        if not any("supported" in r["states"] for r in records):
            log.pop("runs", None)
        else:
            log["guard"] = (
                "Supported = tentative visual evidence; ran = effect unknown. Revise causal steps."
            )
    if stop is not None or log.get("exception"):
        path = source / "stages.json"
        rows = read(path) if path.exists() else []
        failed = next(
            (
                r
                for r in rows
                if r["status"] in ("halt", "exception") and (stop is None or r["step"] == stop)
            ),
            None,
        )
        log["native_stage"] = (
            {k: v for k, v in failed.items() if k != "planned"} if failed else "unknown"
        )
