import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cv_homework.aware.skills import BELL, HAND, STACK

from . import repair as r
from . import run
from .run import MODES, c, e, rp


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

    def test_mapping(self):
        from cv_homework.aware.skills import normalize

        from .semantic import card, physical, translate

        old = ["grasp left red", "place left red center"]
        new = [
            "grasp left red insertion=-0.025 approach_distance=0.1",
            "place left red center height_offset=0.01",
        ]
        decoded = normalize(STACK, [translate(line, native=True) for line in new])
        self.assertEqual(
            decoded, ["grasp left red pre=0.1 depth=0.025", "place left red center z=0.01"]
        )
        self.assertEqual(
            normalize(STACK, [translate(translate(x), native=True) for x in decoded]), decoded
        )
        summary = physical(STACK, old, decoded)
        self.assertEqual(summary[0]["insertion_effect"], "retract")
        self.assertAlmostEqual(summary[0]["after_m"]["axis_travel"], 0.075)
        self.assertIn("insertion -0.035..0.015", card(STACK, True))
        self.assertEqual(translate("press right depth=0.02"), "press right depth=0.02")
        for line in [
            "grasp left red insertion=0.02",
            "grasp left red insertion=0 depth=0.01",
            "grasp left red insertion=-0.03 approach_distance=0.025",
            "grasp_relative left red insertion=nan",
        ]:
            with self.assertRaises(ValueError):
                normalize(STACK, [translate(line, native=True)])

    def test_workspace(self):
        from .evidence import workspace

        steps = [
            "grasp left green & grasp right red",
            "place right red center",
            "retreat right",
            "place_relative left green red",
        ]
        (edge,) = workspace(STACK, steps, 3)
        self.assertEqual(
            (edge["producer"], edge["consumer"], edge["last_motion"]), (2, 3, "vertical only")
        )
        steps[2] = "retreat right x=0.1"
        self.assertIn("lateral", workspace(STACK, steps, 3)[0]["last_motion"])
        self.assertEqual(workspace(STACK, steps, 1), [])
        self.assertTrue(
            workspace(
                HAND, ["grasp left block", "transport left block exchange", "grasp right block"], 2
            )
        )

    def test_ownership(self):
        from .evidence import ownership

        im = np.zeros((100, 160, 3), np.uint8)
        im[20:60, 10:30, 2] = 255
        self.assertFalse(ownership(im))
        im[20:60, 120:150, 1] = 255
        self.assertEqual(ownership(im)["left_bottle"], "red")
        self.assertFalse(ownership(im[:, ::-1]))

    def test_stage(self):
        # Exercise the native dispatcher without importing the renderer or starting a simulator.
        import ast
        from types import SimpleNamespace as NS

        from cv_homework.aware.skills import expand

        from .runtime import observed_move

        source = Path(__file__).resolve().parents[2] / "envs/_base_task.py"
        move = next(
            m
            for m in ast.walk(ast.parse(source.read_text()))
            if isinstance(m, ast.FunctionDef) and m.name == "move"
        )
        scope = {}
        exec("from __future__ import annotations\n" + ast.unparse(move), scope)  # noqa: S102 - repository method only
        for arm, fail in [(False, True), (False, False), (True, True), (True, False)]:
            calls = []
            env = NS(dagger_enabled=False, plan_success=True)

            def planner(calls=calls, fail=fail, env=env, **kwargs):
                calls.append("plan")
                if fail and calls.count("plan") == 2:
                    env.plan_success = False

            def dense(seq, calls=calls):
                calls.append("execute")

            env.left_move_to_pose = planner
            env.right_move_to_pose = planner
            env.together_move_to_pose = planner
            env.set_gripper = lambda **kw: None
            env.take_dense_action = dense
            env.move = lambda *cmd, env=env: scope["move"](env, *cmd)
            ops = expand(
                STACK,
                "place_relative left green red"
                if not arm
                else "grasp left green & grasp right red",
            )
            cmds = [
                (
                    o.arm,
                    [
                        NS(arm_tag=o.arm, action=v, args={}, target_pose=[], target_gripper_pos=0)
                        for v in ("move", "move", "gripper")
                    ],
                )
                for o in ops
            ]
            row = {"completed": [], "status": "exception"}
            self.assertEqual(observed_move(env, ops, cmds, row), not fail)
            self.assertIs(env.take_dense_action, dense)
            self.assertEqual(len(row["completed"]), 1 if fail else 3)
            self.assertEqual(row["release_returned"], not arm and not fail)
            self.assertEqual(calls.count("plan"), 2)
            if fail:
                self.assertEqual(
                    row["failed_group"],
                    ["left.insert", "right.insert"] if arm else ["left.reach_target"],
                )

    def test_feedback_scope(self):
        from . import evidence

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            failed = {
                "step": 0,
                "status": "halt",
                "failed_group": ["left.approach"],
                "completed": [],
            }
            c.write(root / "initial/stages.json", [failed])
            steps = ["grasp left red"]
            seq = [{"folder": "initial", "steps": steps}]
            for mode in ("Semantic", "Spatial", "P3"):
                log = {"motion_stop": 0, "links": []}
                r.augment(STACK, seq, root / "trial", steps, log, mode)
                self.assertEqual(log.get("native_stage"), failed if mode == "P3" else None)
            oldlog = {"motion_stop": 0}
            evidence.refine(STACK, seq, root / "trial", ["grasp right red"], oldlog, [])
            self.assertNotIn("native_stage", oldlog)

    def test_semantic_generation(self):
        from cv_homework.aware.skills import DUAL

        from . import repair

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "P3_2"
            d.mkdir()
            seq = [
                {
                    "folder": "initial",
                    "steps": ["grasp both bottles depth=-0.01", "transport both bottles targets"],
                }
            ]

            def ask(folder, stage, text, refs):
                self.assertIn("insertion=0.01", text)
                self.assertNotIn("depth=-0.01", text)
                return {
                    "program": ["grasp both bottles insertion=-0.012", 1],
                    "reason": "reduce axial travel",
                }

            with patch.object(repair, "original_ask", ask):
                steps, code = repair.generate(DUAL, 23, d, "P3", 2, seq, [])
            self.assertIn("depth=0.012", steps[0])
            self.assertIn("depth=0.012", code)
            change = c.read(d / "physical.json")["changes"][0]
            self.assertEqual(change["insertion_effect"], "retract")
            self.assertAlmostEqual(change["delta_m"]["insertion"], -0.022)

    def test_unknown_vision(self):
        from cv_homework.aware.skills import DUAL

        from . import evidence

        with tempfile.TemporaryDirectory() as tmp:
            a = {
                "step": 0,
                "arm": "right",
                "object": "right_bottle",
                "flag": True,
                "observed": ["possible relative slip"],
                "confidence": "medium",
            }
            with patch.object(evidence, "original_review", return_value=[a]):
                rows = evidence.checked(
                    DUAL,
                    [],
                    Path(tmp),
                    {"events": [{"move_returned": True, "before": {}, "after": {}}]},
                )
            self.assertFalse(rows[0]["flag"])
            self.assertEqual(rows[0]["confidence"], "low")
