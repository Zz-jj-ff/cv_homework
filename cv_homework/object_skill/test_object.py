import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from . import dependencies as dep
from . import repair as r
from . import run, runtime
from . import skills as sk
from .run import MODES, c, e, rp
from .skills import BELL, DUAL, HAND, STACK


class Tests(unittest.TestCase):
    def test_five(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            c.setup()
            cfg = dict(seeds={BELL: [17]}, modes=list(MODES))
            root = Path(tmp)
            c.write(root / "protocol.json", cfg)
            run.bind(ctx, root, cfg)

            def model(messages, **kw):
                d = e.agent.API_LOG.parent
                if d.name == "initial":
                    return json.dumps(dict(steps=["approach_left", "down_left"]))
                self.assertEqual(kw["vision"], d.name in ("BaseRGB_2", "ObjectRGB_2", "Contract_2"))
                if (d / "menu.json").exists():
                    option = c.read(d / "menu.json")[0]
                    return json.dumps(dict(id=0, change=option["change"], why=option["why"]))
                self.assertFalse((d / "menu.json").exists())
                return json.dumps(
                    dict(
                        reason="reduce travel",
                        edits=[
                            dict(at=1, remove=["press left"], insert=["press left depth=0.036"])
                        ],
                    )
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
                        dict(
                            index=0, action="move", before=frames, after=frames, move_returned=True
                        )
                    ]
                )
                rec = dict(
                    seed=seed,
                    events=events,
                    initial_frames=frames,
                    setup_finished=True,
                    final_frames=frames,
                    elapsed_seconds=1,
                    failure_category="task_failure" if d.name == "initial" else "success",
                )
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
                self.assertEqual((folder / "effects.json").exists(), mode == "Contract")
                self.assertEqual(
                    c.read(folder / "feedback.json").get("alarm") is not None, mode in r.VISUAL
                )

    def test_relative(self):
        steps = [
            "grasp_relative left red x=0.01",
            "hover left red center",
            "transport_relative left red center",
            "open_gripper left",
            "retreat_relative left red",
            "grasp right green",
            "place_relative right green red slope=-0.5",
        ]
        self.assertFalse(dep.graph(STACK, steps)["flaws"])
        self.assertIn("place_relative", sk.compile_plan(STACK, steps))
        self.assertIn("red@center", dep.graph(STACK, steps[:2])["missing"])
        self.assertTrue(dep.graph(STACK, [steps[0], steps[4]])["flaws"])
        self.assertTrue(dep.graph(STACK, ["place_relative left red center"])["flaws"])
        r.verify_ast(STACK, steps[:1], steps, r.s.edits(steps[:1], steps))
        for cmd in [
            "grasp_relative left red x=0.026",
            "place_relative left red red",
            "hover left red center clearance=0",
            "grasp_relative left red & retreat_relative right red",
            "transport_relative left red center yaw=1",
            "retreat_relative left green distance=nan",
        ]:
            with self.assertRaises(ValueError):
                sk.normalize(STACK, [cmd])

    def test_arms(self):
        self.assertFalse(
            dep.graph(
                DUAL, ["grasp_relative both bottles", "transport_relative both bottles targets"]
            )["flaws"]
        )
        self.assertTrue(
            dep.graph(HAND, ["grasp left block", "hover left block exchange", "grasp right block"])[
                "flaws"
            ]
        )

    def test_geometry(self):
        p = sk.parse(STACK, "place_relative right green red x=0.025 clearance=0.09 slope=0.5")[0].p
        high, end = runtime.waypoints(
            [0.1, 0.2, 1.1, 1, 0, 0, 0],
            np.array([0.1, 0.2, 1]),
            np.array([0.2, 0.2, 0.9]),
            runtime.rot(np.pi / 2),
            p,
        )
        np.testing.assert_allclose(end[:3], [0.2, 0.225, 1])
        np.testing.assert_allclose(high[:3], [0.2, 0.27, 1.09])
        p["yaw"] = 0.4
        _, end = runtime.waypoints(
            [0.1, 0.2, 1.1, 1, 0, 0, 0], np.array([0, 0.2, 1]), np.zeros(3), np.eye(3), p
        )
        np.testing.assert_allclose(
            end[:3], np.array([0.025, 0, 0]) + runtime.rot(0.4) @ [0.1, 0, 0.1]
        )

    def test_command(self):
        env = MagicMock()
        env.robot.get_left_ee_pose.return_value = [0, 0, 1, 1, 0, 0, 0]
        env.box.get_pose.return_value = SimpleNamespace(p=np.array([0.1, 0, 1]), q=[1, 0, 0, 0])
        env.move_to_pose.side_effect = lambda arm, pose: (arm, ["move"])
        env.open_gripper.return_value = ("left", ["release"])
        for name, want in [
            ("hover", ["move"]),
            ("transport_relative", ["move", "move"]),
            ("place_relative", ["move", "move", "release"]),
        ]:
            op = sk.parse(HAND, name + " left block exchange")[0]
            self.assertEqual(runtime.command(env, HAND, op, str)[1], want)

    def test_effect(self):
        from .effects import assess

        a = np.zeros((200, 200, 3), np.uint8)
        self.assertEqual(assess(a, a, "red", "", "lift")[1], "low")
        a[100:120, 30:50, 2] = 255
        self.assertTrue(assess(a, a, "red", "", "lift")[-1])
        b = a.copy()
        b[130:150, 110:140, 1] = 255
        self.assertTrue(assess(a, b, "red", "green", "place")[-1])

    def test_group_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in MODES:
                d = Path(tmp) / mode
                d.mkdir()
                with (
                    patch.object(
                        r.b.v2_model,
                        "ask",
                        return_value={"steps": ["grasp_relative left red"], "reason": "test"},
                    ),
                    self.assertRaises(ValueError),
                ):
                    r.generate(STACK, 10, d, mode, 1, [], [])
            for t in sk.GOAL:
                from cv_homework.param.skills import card

                self.assertEqual(card(t), sk.card(t))
                self.assertFalse("retreat_relative" in r.prompt(t, [["wait"]], {}, False, []))
                self.assertIn("retreat_relative", r.prompt(t, [["wait"]], {}, True, []))

    def test_local_grasp(self):
        env = MagicMock()
        env.box.get_pose.return_value = SimpleNamespace(p=np.zeros(3), q=[1.0, 0.0, 0.0, 0.0])
        actions = [
            SimpleNamespace(action="move", target_pose=[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            for _ in range(2)
        ]
        env.grasp_actor.return_value = ("left", actions)
        op = sk.parse(HAND, "grasp_relative left block x=0.01 entry_y=-0.02")[0]
        runtime.command(env, HAND, op, str)
        self.assertEqual(actions[0].target_pose[:2], [0.01, -0.02])
        self.assertEqual(actions[1].target_pose[:2], [0.01, 0.0])

    def test_development_replay(self):
        from cv_homework.eval80 import stack

        with tempfile.TemporaryDirectory() as tmp, stack.bind():
            n = 0
            for task in [BELL, HAND, DUAL]:
                src = (
                    Path(__file__).resolve().parents[1]
                    / "outputs/v9_dev"
                    / (task + "_601")
                    / "initial"
                )
                if not (src / "execution.json").exists():
                    continue
                seq = [dict(steps=sk.normalize(task, c.read(src / "steps.json")), folder=str(src))]
                for mode in MODES:
                    d = Path(tmp) / task / mode
                    d.mkdir(parents=True)
                    history, log, images = r.context(
                        task, seq, d, mode in r.VISUAL, mode == "Contract"
                    )
                    self.assertLessEqual(
                        len(r.prompt(task, history, log, mode in r.EXTENDED, images)), 6000
                    )
                    if mode not in r.VISUAL:
                        self.assertFalse(images or "visual_contract" in log)
                    if mode == "Contract":
                        self.assertEqual(len(images), 2)
                        self.assertTrue(log["visual_contract"])
                    n += 1
            if n:
                self.assertEqual(n, 15)

    def test_actual_stops_and_compilation(self):
        root = Path(__file__).resolve().parents[1] / "outputs/object_probes"
        for arm in ("left", "right"):
            src = root / f"81901_{arm}_staged"
            if not (src / "probe.json").exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                steps = c.read(src / "steps.json")
                history, log, refs = r.context(
                    STACK, [dict(steps=steps, folder=str(src))], d, True, True
                )
                stop = c.read(src / "probe.json")["planner_stop"]
                self.assertEqual(log.get("motion_stop"), stop)
                self.assertEqual(len(refs), 2)
                self.assertIn("visual_contract", log)
                self.assertNotIn("target_pose", json.dumps(log))
                self.assertLessEqual(len(r.prompt(STACK, history, log, True, refs)), 6000)

    def test_relative_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = [
                "grasp left red",
                "place left red center",
                "grasp right green",
                "place right green red",
            ]
            resp = dict(
                program=[0, 1, 2, "place_relative right green red clearance=0.12 yaw=0.2"],
                reason="adjust approach",
            )
            for mode in MODES:
                folder = root / mode
                folder.mkdir()
                with patch.object(r.b.v2_model, "ask", return_value=resp):
                    args = (STACK, 11, folder, mode, 2, [dict(steps=old, folder="initial")], [])
                    if mode in r.EXTENDED:
                        steps, code = r.generate(*args)
                        self.assertIn("place_relative", code)
                        self.assertEqual(steps[-1], resp["program"][-1])
                    else:
                        with self.assertRaises(ValueError):
                            r.generate(*args)
