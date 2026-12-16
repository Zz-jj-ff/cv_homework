"""Opt-in time parameterization for direct CLIK paths."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from cv_homework.planner_fallback import MplibPlannerAdapter


def settle(path):
    if path['status'] != 'Success':
        return path
    start, goal = path['position'][[0, -1]]
    delta = goal - start
    # Cubic smoothstep has peak normalized speed 1.5. Limit step to .01 rad.
    n = max(30, int(np.ceil(150 * np.max(np.abs(delta)))))
    t = np.linspace(0., 1., n + 1)[:, None]
    t = np.vstack((t, np.ones((25, 1))))
    return dict(path, position=start + (3 - 2*t)*t*t*delta,
                velocity=6*t*(1-t)*delta*(250/n))


@contextmanager
def smooth():
    original = MplibPlannerAdapter._direct_clik_path

    def planned(*args, **kwargs):
        return settle(original(*args, **kwargs))

    with patch.object(MplibPlannerAdapter, '_direct_clik_path', planned):
        yield
