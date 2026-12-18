"""Resolve revolute IK winding before the shared cubic interpolator."""

from unittest.mock import patch

import numpy as np
from cv_homework.eval80.common import write
from cv_homework.p3 import runtime
from cv_homework.planner_fallback import MplibPlannerAdapter


def resolve(path, planner, log):
    if path["status"] != "Success":
        return path
    start, goal = path["position"][[0, -1]]
    target = goal.copy()
    period = 2 * np.pi
    row = {"raw_max_delta": float(np.max(np.abs(goal - start))), "turns": []}
    log.append(row)
    for i, j in enumerate(planner.move_group_joint_indices):
        if not planner.joint_types[j].startswith("JointModelR"):
            continue
        lo, hi = planner.joint_limits[j]
        low = np.ceil((lo - goal[i] - 1e-6) / period)
        high = np.floor((hi - goal[i] + 1e-6) / period)
        if low > high:
            row["infeasible"] = True
            return {"status": "IK Failed! no equivalent joint angle within bounds"}
        turns = int(np.clip(np.rint((start[i] - goal[i]) / period), low, high))
        target[i] += turns * period
        row["turns"].append(turns)
    row["max_delta"] = float(np.max(np.abs(target - start)))
    # v3_motion.settle consumes endpoints only and recomputes all velocities.
    return dict(path, position=np.stack([start, target]))


def execute(task, seed, d, code, probe=False):
    original = MplibPlannerAdapter._direct_clik_path
    log = []

    def direct(self, *args, **kwargs):
        return resolve(original(self, *args, **kwargs), self._planner.planner, log)

    with patch.object(MplibPlannerAdapter, "_direct_clik_path", direct):
        try:
            return runtime.execute(task, seed, d, code, probe)
        finally:
            if log:
                write(d / "winding.json", log)
