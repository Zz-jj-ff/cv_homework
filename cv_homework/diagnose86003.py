"""Operator-only reproduction of an archived program, no model calls."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from cv_homework import run_agent
from cv_homework.aware.skills import compile_plan
from cv_homework.eval80 import common as c
from cv_homework.eval80 import stack
from cv_homework.final7 import motion
from cv_homework.p3 import runtime

root = Path(__file__).resolve().parent / "outputs"
task = "stack_blocks_two"
src = root / "p3_sol_dev/stack_blocks_two_86003/initial"
steps = c.read(src / "steps.json")
(root / "diagnose86003").mkdir(exist_ok=True)
d = Path(tempfile.mkdtemp(dir=root / "diagnose86003"))
print(d, flush=True)
import numpy as np

original = runtime.evaluate


def observe(env, task, node, tag, rows):
    tick = env._step_simulation
    data = []

    def trace():
        ret = tick()
        data.append([*env.block1.get_pose().p.tolist(), *env.block2.get_pose().p.tolist()])
        return ret

    with patch.object(env, "_step_simulation", trace):
        try:
            return original(env, task, node, tag, rows)
        finally:
            if data:
                x = np.asarray(data)
                np.save(d / f"step{len(rows)}.npy", x)
                print(len(rows), len(x), x[0], x[-1], np.isfinite(x).all(), flush=True)


with (
    stack.bind(),
    patch.object(run_agent, "save", c.write),
    patch.object(runtime, "evaluate", observe),
):
    r = (motion if "--fixed" in sys.argv else runtime).execute(
        task, 86003, d, compile_plan(task, steps)
    )
    print(r.get("failure_category"), r.get("exception"))
