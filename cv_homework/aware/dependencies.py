"""Symbolic expectations only. No scene queries or reference solutions."""

from functools import lru_cache

from .skills import BASE, BELL, DUAL, HAND, STACK, expand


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
            if any(BASE.get(o.name, o.name) in ("open_gripper", "place") for o in ops) and any(
                BASE.get(o.name, o.name) == "grasp" for o in ops
            ):
                flaws.append([i, "simultaneous_acquire_release", None])
            if any(
                BASE.get(o.name, o.name)
                in ("lift", "move_relative", "move_to", "rotate", "transport", "place")
                and held.get(o.arm)
                for o in ops
            ) and len({v[0] for v in held.values()}) < len(held):
                flaws.append([i, "coupled_motion", None])
        adds = []
        for op in ops:
            a, v = op.arm, BASE.get(op.name, op.name)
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
                    if peer != op.obj:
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
                if op.name == "hover":
                    where.pop(op.obj, None)
                    adds.append("above:" + op.target)
                else:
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
        nodes.append({"skill": key, "adds": adds})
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
    return {"nodes": nodes, "links": links, "risks": risks, "flaws": flaws, "missing": missing}
