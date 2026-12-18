import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import dependencies as dep
from . import repair as r
from . import run
from . import skills as sk
from .run import MODES, c, e, rp
from .skills import BELL, HAND, STACK


class Tests(unittest.TestCase):
    def test_five(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            c.setup()
            cfg = {"seeds": {BELL: [17]}, "modes": list(MODES)}
            root = Path(tmp)
            c.write(root / "protocol.json", cfg)
            run.bind(ctx, root, cfg)

            def model(messages, **kw):
                d = e.agent.API_LOG.parent
                if d.name == "initial":
                    return json.dumps({"steps": ["approach_left", "down_left"]})
                self.assertEqual(kw["vision"], True)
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
                self.assertEqual((api.call_count, execute.call_count), (6, 7))
            rp.report(root)
            self.assertEqual(c.read(root / "summary.json")["completed"], 5)
            for mode in MODES:
                folder = root / "click_bell_17" / (MODES[mode] + "_2")
                self.assertEqual((folder / "effects.json").exists(), mode in MODES)
                self.assertEqual(
                    c.read(folder / "feedback.json").get("alarm") is not None, mode in r.VISUAL
                )

    def test_swap(self):
        from . import guidance as gd

        s = ["grasp left red", "lift left"]
        self.assertEqual(gd.swap(STACK, s), ["grasp right red", "lift right"])
        with self.assertRaises(ValueError):
            gd.swap(HAND, s)
        with self.assertRaises(ValueError):
            sk.normalize(STACK, ["lift right & lift right"])

    def test_trace(self):
        from . import guidance as gd

        steps = ["lift left"] * 5
        rec = {"events": [{"index": i, "move_returned": i < 3} for i in range(4)]}
        rows = [
            {"step": i, "flag": i == 2, "confidence": "medium", "observed": ["rise visible"]}
            for i in [0, 2]
        ]
        self.assertEqual(
            gd.trace(STACK, steps, rec, rows)["states"],
            ["supported", "ran", "suspect", "halt", "unseen"],
        )

    def test_p1(self):
        from . import guidance as gd

        root = Path(__file__).resolve().parents[1] / "outputs/object_sol_dev"
        if not root.exists():
            root = Path(__file__).resolve().parent / "fixtures/p1"
        d = root / "stack_blocks_two_82003"
        seq = [c.read(d / f / "result.json") for f in ("initial", "Contract_2")]
        records = gd.ledger(STACK, seq, d)
        proposal = c.read(d / "Contract_3/steps.json")
        self.assertEqual(gd.rollback(records, proposal), 2)
        self.assertIsNone(gd.rollback(records, gd.swap(STACK, proposal)))
        old = c.read(root / "handover_block_82042/Contract_2/steps.json")
        h = gd.causes(HAND, old, dep.graph(HAND, old)["links"], 4)
        self.assertTrue({2, 3} <= {i for i, _, _ in h}, h)
        raw = json.loads((root / "stack_blocks_two_82004/initial/model_response.txt").read_text())[
            "steps"
        ]
        plan = sk.normalize(STACK, raw)
        self.assertEqual(plan[3], "grasp left green & retreat right")
        self.assertFalse(dep.graph(STACK, plan)["flaws"])
        sk.compile_plan(STACK, plan)

    def test_ablation(self):
        from . import guidance as gd

        with tempfile.TemporaryDirectory() as tmp:
            for mode in MODES:
                log = {"links": []}
                gd.augment(STACK, [], Path(tmp) / "attempt", mode, ["grasp left red"], log)
                self.assertEqual("arms" in log, mode not in ("Contract", "NoArm"))
                self.assertEqual("runs" in log, mode not in ("Contract", "NoGuard"))
                self.assertEqual("upstream_hypotheses" in log, mode not in ("Contract", "NoCause"))

    def test_crossing(self):
        from . import guidance as gd

        steps = ["grasp left red", "lift left"]
        self.assertEqual(
            gd.arm_info(STACK, {"red": "right"}, steps, [])["possible_crossings"],
            [[0, "left", "red"]],
        )
        self.assertEqual(
            gd.arm_info(STACK, {"red": "midline"}, steps, [])["possible_crossings"], []
        )
        self.assertEqual(
            r.splice(STACK, steps, {"program": [0, 1], "reason": "crossing"}, True),
            ["grasp right red", "lift right"],
        )
