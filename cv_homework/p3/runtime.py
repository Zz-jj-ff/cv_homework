"""Observe native move boundaries. Do not split, replay or alter action lists."""

from contextlib import ExitStack
from unittest.mock import patch

from cv_homework import run_agent as agent
from cv_homework.aware import runtime as parent
from cv_homework.aware.skills import BASE, decode_node, expand
from cv_homework.eval80.common import write


def labels(op, actions):
    kind = BASE.get(op.name, op.name)
    count = sum(a.action == "move" for a in actions)
    result = []
    for a in actions:
        if a.action == "gripper":
            stage = (
                "release"
                if kind in ("place", "open_gripper")
                else "close"
                if kind in ("grasp", "close_gripper", "approach")
                else "gripper"
            )
        elif kind == "grasp":
            stage = "approach" if count > 1 else "insert"
        elif kind in ("place", "transport"):
            stage = "approach" if count > 1 or op.name == "hover" else "reach_target"
        else:
            stage = kind
        if a.action == "move":
            count -= 1
        result.append(f"{op.arm}.{stage}")
    return result


def observed_move(env, ops, commands, row):
    parts = [labels(op, cmd[1]) for op, cmd in zip(ops, commands, strict=True)]
    phases = [[p[i] for p in parts if i < len(p)] for i in range(max(map(len, parts)))]
    row["planned"] = phases
    completed = row["completed"]

    def wrap(fn):
        def observe(*args, **kw):
            ret = fn(*args, **kw)
            if env.plan_success and len(completed) < len(phases):
                completed.append(phases[len(completed)])
            return ret

        return observe

    with ExitStack() as ctx:
        for key in ("together_move_to_pose", "take_dense_action"):
            ctx.enter_context(patch.object(env, key, wrap(getattr(env, key))))
        try:
            result = env.move(*commands)
            row["status"] = (
                "returned"
                if result is True and env.plan_success
                else "halt"
                if result is False or not env.plan_success
                else "unknown"
            )
            return result
        finally:
            n = len(completed)
            if row["status"] != "returned":
                row["failed_group"] = phases[n] if n < len(phases) else "unknown"
            row["release_returned"] = any(
                s.endswith(".release") for phase in completed for s in phase
            )


def evaluate(env, task, node, tag, rows):
    row = {"step": len(rows), "completed": [], "status": "exception"}
    rows.append(row)
    ops = expand(task, decode_node(node))
    if not env.plan_success:
        row["status"] = "skipped"
        return False
    if ops[0].name == "wait":
        ok = parent.evaluate(env, task, node, tag)
        row["status"] = "returned" if ok else "halt"
        return ok
    row["failed_group"] = "command_setup"
    commands = [parent.command(env, task, op, tag) for op in ops]
    if not env.plan_success:
        row["status"] = "halt"
        return env.move(*commands)
    row.pop("failed_group")
    return observed_move(env, ops, commands, row)


def execute(task, seed, d, code, probe=False):
    rows = []

    def observe(env, task, node, tag):
        return evaluate(env, task, node, tag, rows)

    with (
        patch.object(agent, "ALLOWED", {"move", "skill"}),
        patch.object(agent, "evaluate_action", observe),
    ):
        try:
            return parent.execute_original(task, seed, d, code, probe)
        finally:
            if rows:
                write(d / "stages.json", rows)
