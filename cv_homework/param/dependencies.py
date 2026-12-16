"""Symbolic expectations only. No scene queries or reference solutions."""

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

from cv_homework import v9_search as s

from .skills import BELL, DUAL, HAND, NAMES, STACK, TARGETS, Op, aliases, expand, parse


@lru_cache(16384)
def operations(task, line):
    return expand(task, line)


def graph(task, seq):
    held, where, aligned, last, placed, near = {}, {}, {}, {}, {}, {}
    nodes, links, flaws, risks = [], [], [], []
    acquired = set()
    transferred = pressed = False
    for i, key in enumerate(seq):
        ops = operations(task, key)
        if pressed:
            flaws.append([i, "after_terminal_press", None])
        if len(ops) > 1:
            if any(o.name in ("open_gripper", "place") for o in ops) and any(
                o.name == "grasp" for o in ops
            ):
                flaws.append([i, "simultaneous_acquire_release", None])
            if any(
                o.name in ("lift", "move_relative", "move_to", "rotate", "transport", "place")
                and held.get(o.arm)
                for o in ops
            ) and len(set(v[0] for v in held.values())) < len(held):
                flaws.append([i, "coupled_motion", None])
        adds = []
        for op in ops:
            a, v = op.arm, op.name
            other = "right" if a == "left" else "left"
            obj, producer = held.get(a, (None, None))
            peer, source = held.get(other, (None, None))
            if a in last:
                links.append([last[a], i, "order:" + a])
            if v == "wait":
                links.extend([j, i, "hold:" + side] for side, j in last.items())
                last.update(left=i, right=i)
                continue
            last[a] = i
            if obj:
                links.append([producer, i, "held:" + obj])
            if v in ("grasp", "approach"):
                if obj:
                    flaws.append([i, "occupied:" + a, producer])
                if op.obj in where.values():
                    flaws.append([i, "moving_support", None])
                if peer == op.obj:
                    if task != HAND or where.get(peer) != "exchange":
                        flaws.append([i, "shared_grasp_requires_exchange", source])
                    else:
                        links.extend([[source, i, "support"], [placed[peer], i, "exchange"]])
                        if v == "grasp" and a == "right":
                            transferred = True
                if v == "approach":
                    aligned[a] = (op.obj, i)
                    adds.append("aligned:" + a)
                else:
                    if task == HAND and not acquired and a != "left":
                        flaws.append([i, "first:left", None])
                    if task == HAND and acquired and not peer and where.get(op.obj) == "exchange":
                        flaws.append([i, "unprotected_transfer", None])
                    if aligned.get(a, (None,))[0] == op.obj:
                        links.append([aligned[a][1], i, "approach"])
                    held[a] = (op.obj, i)
                    acquired.add(a)
                    near[a] = i
                    adds.append("held:" + a)
                    if not peer == op.obj:
                        where.pop(op.obj, None)
            if v in ("align", "press"):
                if a not in aligned:
                    flaws.append([i, "unaligned:" + a, None])
                else:
                    links.append([aligned[a][1], i, "aligned:" + a])
                if v == "press":
                    pressed = True
            if v not in ("align", "approach", "close_gripper"):
                aligned.pop(a, None)
            if v == "lift" and not obj:
                flaws.append([i, "lift_empty:" + a, None])
            if v in ("transport", "place"):
                if obj != op.obj:
                    flaws.append([i, "requires:" + op.obj, producer])
                if op.target == peer:
                    flaws.append([i, "moving_support", source])
                if op.target in placed:
                    links.append([placed[op.target], i, "support:" + op.target])
                if other in near and not peer:
                    risks.append([i, "shared_zone", other, near[other]])
                where[op.obj] = op.target
                placed[op.obj] = i
                adds.append("at:" + op.target)
            if v in ("lift", "move_relative", "move_to", "rotate", "transport", "place") and obj:
                if peer == obj:
                    flaws.append([i, "shared_load", source])
                if v not in ("transport", "place"):
                    where.pop(obj, None)
            if v in ("place", "open_gripper"):
                if obj:
                    if task == HAND and peer != obj and where.get(obj) != "pad":
                        flaws.append([i, "unsupported_release", producer])
                    if peer == obj:
                        links.append([source, i, "receiver"])
                    held.pop(a)
                    near[a] = i
                adds.append("free:" + a)
            if v == "retreat":
                if obj:
                    flaws.append([i, "retreat_holding", producer])
                near.pop(a, None)
        nodes.append(dict(skill=key, adds=adds))
    missing = []
    if task == BELL and not pressed:
        missing.append("pressed")
    if task == HAND:
        if not transferred:
            missing.append("transfer:right")
        if where.get("block") != "pad":
            missing.append("at:pad")
    if task == STACK:
        missing.extend(
            o + "@" + t for o, t in [("red", "center"), ("green", "red")] if where.get(o) != t
        )
    if task == DUAL:
        for a in ("left", "right"):
            if a not in held or where.get(a + "_bottle") != a + "_target":
                missing.append("held_at_target:" + a)
    else:
        missing.extend("release:" + a for a in held)
    flaws.extend([len(seq), m, None] for m in missing)
    return dict(nodes=nodes, links=links, risks=risks, flaws=flaws, missing=missing)


def vocabulary(task, old):
    # V9 is discrete. Sample the shared continuous API near the current program.
    from .skills import R, normalize

    seeds = list(aliases(task).values()) + list(old) + ["wait"]
    for a in ("left", "right"):
        seeds.extend(
            [
                f"align {a} x=0.01",
                f"align {a} x=-0.01",
                f"rotate {a} yaw=0.2",
                f"rotate {a} yaw=-0.2",
                f"move_relative {a} z=0.03",
                f"move_to {a} x={-0.2 if a == 'left' else 0.2} y=0 z=1",
                f"retreat {a}",
                f"open_gripper {a}",
                f"close_gripper {a}",
            ]
        )
        for obj in NAMES[task]:
            if task == DUAL and not obj.startswith(a):
                continue
            seeds.append(f"approach {a} {obj}")
            if task != BELL:
                seeds.extend([f"grasp {a} {obj}", f"lift {a}"])
                for t in TARGETS[task]:
                    if (
                        obj == t
                        or (task == HAND and (a == "left") != (t == "exchange"))
                        or (task == DUAL and not t.startswith(a))
                    ):
                        continue
                    seeds.extend(f"{v} {a} {obj} {t}" for v in ("place", "transport"))
    for line in old:
        ops = parse(task, line)
        for j, op in enumerate(ops):
            for k, (lo, hi, _) in R[op.name][0].items():
                step = {"cycles": 1, "yaw": 0.15, "pos": 0.05}.get(k, 0.01)
                for sign in (-1, 1):
                    x = round(op.p[k] + sign * step, 5)
                    if lo <= x <= hi:
                        params = dict(op.p, **{k: x})
                        new = list(ops)
                        new[j] = Op(op.name, op.arm, op.obj, op.target, tuple(params.items()))
                        seeds.append(" & ".join(o.text() for o in new))
    spec = {}
    for line in seeds:
        try:
            key = normalize(task, [line])[0]
        except ValueError:
            continue
        ops = parse(task, key)
        spec[key] = dict(verb=ops[0].verb, arm=ops[0].arm if len(ops) == 1 else "both")
    return dict(sorted(spec.items()))


original_blocks = s.blocks


def retrieve(task, old, focus):
    # Keep V9 block retrieval on its original finite alphabet. New parameter values
    # and generic operators also participate in V9 local expansion and reordering.
    from cv_homework.eval80 import stack

    names = aliases(task)
    reverse = {v: k for k, v in names.items()}
    symbolic = [reverse.get(t, t) for t in old]
    with patch.object(s, "schemas", stack.schemas), patch.object(s, "graph", stack.graph):
        plans = list(original_blocks(task, symbolic, focus))
    for seq, kind in plans:
        yield [names[x] for x in seq], kind


@contextmanager
def search_space(task, old):
    spec = vocabulary(task, old)
    with (
        patch.object(s, "blocks", retrieve),
        patch.object(s, "graph", graph),
        patch.object(s, "schemas", lambda _: (spec, ["left", "right"])),
    ):
        yield
