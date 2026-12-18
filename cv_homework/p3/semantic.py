"""Model-facing signed parameters. The stored AST uses the P2 canonical vocabulary."""

import re

from cv_homework.aware import skills as sk

legacy_card = sk.repair_card


def names(name):
    kind = sk.BASE.get(name, name)
    if kind == "grasp":
        return {"pre": "approach_distance", "depth": "insertion"}
    if kind == "approach":
        return {"pre": "approach_distance"}
    if kind in ("transport", "place"):
        return {"z": "height_offset"}
    return {}


def translate(line, *, native=False):
    if not isinstance(line, str):
        return line
    parts = []
    for piece in line.split("&"):
        words = piece.split()
        if not words:
            return line
        fields = names(words[0])
        if native:
            fields = {v: k for k, v in fields.items()}
        for i, word in enumerate(words):
            key, sep, value = word.partition("=")
            if sep and key in fields:
                if "insertion" in (key, fields[key]):
                    sk.ensure(
                        re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", value),
                        "Invalid insertion",
                    )
                    value = str(-float(value))
                words[i] = fields[key] + "=" + value
        parts.append(" ".join(words))
    return " & ".join(parts)


def decode(obj):
    for key in ("steps", "program"):
        if isinstance(obj.get(key), list):
            obj[key] = [translate(x, native=True) for x in obj[key]]
    if isinstance(obj.get("edits"), list):
        for edit in obj["edits"]:
            if isinstance(edit, dict):
                for key in ("remove", "insert"):
                    if isinstance(edit.get(key), list):
                        edit[key] = [translate(x, native=True) for x in edit[key]]
    return obj


def card(task, extended):
    text = legacy_card(task, extended)
    text = text.replace(
        "pre and grasp depth are approach-axis standoffs (depth<pre); press depth down.",
        "Grasp insertion (m): positive advances past nominal, negative stops short. Travel=approach_distance+insertion>0. Press depth down.",
    )
    text = text.replace("transport/place xyz", "transport/place x,y,height_offset").replace(
        "target-local xyz", "target-local x,y,height_offset"
    )
    lines = []
    for line in text.splitlines():
        name = line.split(" ", 1)[0]
        if name in sk.R:
            for key, mapped in names(name).items():
                line = line.replace(" " + key + " ", " " + mapped + " ", 1)
            line = line.replace("insertion -0.015..0.035", "insertion -0.035..0.015")
        lines.append(line)
    return "\n".join(lines)


def physical(task, old, new):
    def collect(steps):
        result = {}
        for i, line in enumerate(steps):
            for o in sk.expand(task, line):
                fields = names(o.name)
                if not fields:
                    continue
                k = (sk.BASE.get(o.name, o.name), o.arm, o.obj, o.target)
                params = {v: -o.p[p] if v == "insertion" else o.p[p] for p, v in fields.items()}
                if "insertion" in params:
                    params["axis_travel"] = params["approach_distance"] + params["insertion"]
                result.setdefault(k, []).append((i, params))
        return result

    before = collect(old)
    rows = []
    for key, items in collect(new).items():
        for j, (i, values) in enumerate(items):
            prev = before.get(key, [])
            idx, prior = prev[j] if j < len(prev) else (None, {})
            change = {
                k: round(v - prior[k], 9) for k, v in values.items() if k in prior and prior[k] != v
            }
            rows.append(
                {
                    "step": i,
                    "previous_step": idx,
                    "binding": key,
                    "before_m": prior,
                    "after_m": values,
                    "delta_m": change,
                    "insertion_effect": "advance"
                    if change.get("insertion", 0) > 0
                    else "retract"
                    if change.get("insertion", 0) < 0
                    else None,
                }
            )
    return rows
