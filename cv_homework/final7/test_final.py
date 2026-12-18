import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cv_homework.aware.skills import BELL

from . import run
from .run import MODES, c, e, rp


class Tests(unittest.TestCase):
    def test_seven(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            c.setup()
            cfg = {"seeds": {BELL: [17]}, "modes": list(MODES)}
            root = Path(tmp)
            c.write(root / "protocol.json", cfg)
            run.bind(ctx, root, cfg)

            def model(messages, **kw):
                d = e.agent.API_LOG.parent
                if d.name in ("initial", "Resample_2"):
                    return json.dumps({"steps": ["approach_left", "down_left"]})
                self.assertEqual(kw["vision"], d.name not in ("B2_2", "P3Blind_2"))
                if (d / "menu.json").exists():
                    option = c.read(d / "menu.json")[0]
                    return json.dumps({"id": 0, "change": option["change"], "why": option["why"]})
                self.assertFalse((d / "menu.json").exists())
                return json.dumps(
                    {
                        "reason": "reduce travel",
                        "edits": [
                            {
                                "at": 1,
                                "remove": ["press left"],
                                "insert": ["press left depth=0.036"],
                            }
                        ],
                    }
                )

            def sim(task, seed, d, code, probe=False):
                import cv2

                frames = {v: v + ".png" for v in e.base.VIEWS}
                for f in frames.values():
                    cv2.imwrite(str(d / f), np.zeros((90, 120, 3), np.uint8))
                events = (
                    []
                    if probe
                    else [
                        {
                            "index": 0,
                            "action": "move",
                            "before": frames,
                            "after": frames,
                            "move_returned": True,
                        }
                    ]
                )
                rec = {
                    "seed": seed,
                    "events": events,
                    "initial_frames": frames,
                    "setup_finished": True,
                    "final_frames": frames,
                    "elapsed_seconds": 1,
                    "failure_category": "task_failure" if d.name == "initial" else "success",
                }
                c.write(d / "execution.json", rec)
                return rec

            with (
                patch.object(e.signal, "signal"),
                patch.object(e, "execute", side_effect=sim) as execute,
                patch.object(e.agent, "structured_call", side_effect=model) as api,
            ):
                for _ in range(2):
                    e.run(BELL, 17, list(MODES))
                self.assertEqual((api.call_count, execute.call_count), (7, 8))
            rp.report(root)
            self.assertEqual(c.read(root / "summary.json")["completed"], 7)
            case = root / "click_bell_17"
            self.assertEqual(
                c.read(case / "initial/input_scope.json")["prompt_hash"],
                c.read(case / "Resample_2/input_scope.json")["prompt_hash"],
            )
            self.assertFalse((case / "B1_2").exists())
            self.assertFalse((case / "Resample_2/feedback.json").exists())
            for mode in ("B2", "P3Blind", "B3", "P2", "P3"):
                f = case / (mode + "_2")
                self.assertEqual(
                    c.read(f / "input_scope.json")["images"], 0 if mode in ("B2", "P3Blind") else 2
                )
                self.assertEqual((f / "effects.json").exists(), mode in ("P2", "P3"))
                if mode in ("B2", "P3Blind"):
                    for key in (
                        "visual_contract",
                        "alarm",
                        "initial_image_side",
                        "head_RGB_before_after_step",
                    ):
                        self.assertNotIn(key, (f / "feedback.json").read_text())
            self.assertEqual(len(c.read(root / "summary.json")["vision"]), 1)

    def test_winding(self):
        from types import SimpleNamespace

        from .motion import resolve

        p = SimpleNamespace(
            joint_types=["JointModelRZ", "JointModelPX"],
            joint_limits=[[-2, 2], [-10, 10]],
            move_group_joint_indices=[0, 1],
        )

        def target(q):
            return resolve(
                {"status": "Success", "position": np.array([[0.0, 0.0], [q, 7.0]])}, p, []
            )

        self.assertTrue(np.allclose(target(10 * np.pi + 1)["position"][-1], [1, 7]))
        self.assertNotEqual(target(3.0)["status"], "Success")
