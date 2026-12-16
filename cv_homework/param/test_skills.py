import ast
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from cv_homework.v3_motion import settle

from . import dependencies as dep
from . import repair as r
from . import run, runtime
from . import skills as sk
from .run import MODES, c, e, rp
from .skills import BELL, DUAL, HAND, STACK

EXAMPLES = dict(
    grasp="grasp left block",
    approach="approach right block",
    align="align left",
    lift="lift left",
    move_relative="move_relative right",
    move_to="move_to left",
    transport="transport right block pad",
    place="place left block exchange",
    retreat="retreat left",
    rotate="rotate right",
    open_gripper="open_gripper both",
    close_gripper="close_gripper right",
    press="press left",
    wait="wait",
)


def coverage():
    rows = []
    for name, (schema, effect) in sk.R.items():
        task = BELL if name == "press" else HAND
        for k, (lo, hi, d) in schema.items():
            args = {
                key: (1 if key == "z" else 0)
                for key, (_, _, default) in schema.items()
                if default is None
            }
            if k == "depth" and name == "grasp":
                args["pre"] = 0.08

            def check(x):
                line = (
                    EXAMPLES[name]
                    + " "
                    + " ".join(f"{key}={v}" for key, v in dict(args, **{k: x}).items())
                )
                try:
                    code = sk.compile_plan(task, [line])
                    token = sk.decode_node(ast.parse(code).body[0].body[0].value)
                    return sk.parse(task, token)[0].p[k] == x
                except ValueError:
                    return False

            tests = [
                check(lo),
                check(hi),
                not check(lo - 0.001),
                not check(hi + 0.001),
                not check("NaN"),
                not check("inf"),
            ]
            rows.append(
                dict(
                    skill=name,
                    param=k,
                    min=lo,
                    max=hi,
                    default=d,
                    passed=sum(tests),
                    checks=len(tests),
                )
            )
    return rows


class Tests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(set(sk.R), set(EXAMPLES))
        for row in coverage():
            self.assertEqual(row["checks"], row["passed"], row)

    def test_aliases(self):
        for task in sk.GOAL:
            for key, token in sk.aliases(task).items():
                self.assertEqual(sk.compile_plan(task, [key]), sk.compile_plan(task, [token]))
            for key in sk.v1.SKILLS.get(task, {}):
                steps = ["present_left", "grasp_right", key] if key == "release_left" else [key]
                self.assertIn("self.move(", sk.legacy_python(task, steps))
        self.assertEqual(sk.normalize(HAND, ["grasp_right_near"]), ["grasp right block pre=0.045"])

    def test_injection(self):
        for bad in (
            "grasp right block pre=nan",
            "open_left()",
            "approach left unknown",
            "lift left z=0.1 z=0.2",
            "move_to left x=0",
            "wait cycles=1.5",
            "move_to both x=0 y=0 z=1",
            "rotate left yaw=1",
            "grasp left block & grasp right block",
            "grasp left block depth=0.03 pre=0.026",
            "retreat left & lift left",
        ):
            with self.assertRaises(ValueError, msg=bad):
                sk.compile_plan(HAND, [bad])
        for text in (
            "self.move(self.skill(self.state))",
            "self.move(self.__dict__)",
            'self.move(self.skill("wait"),self.skill("wait"))',
        ):
            with self.assertRaises(ValueError):
                sk.decode_node(ast.parse(text).body[0].value)

    def test_graph(self):
        for task, steps in [
            (HAND, ["lift left"]),
            (HAND, ["grasp_left", "open_left"]),
            (STACK, ["grasp_left_red", "carry_right_red_to_center"]),
            (BELL, ["press right"]),
            (HAND, ["grasp_left", "grasp_right"]),
            (HAND, ["grasp_left", "retreat_left"]),
        ]:
            self.assertTrue(any(i < len(steps) for i, _, _ in dep.graph(task, steps)["flaws"]))
        self.assertFalse(dep.graph(DUAL, ["grasp_both", "carry_both_targets"])["flaws"])
        self.assertFalse(
            dep.graph(BELL, ["approach left bell", "align left y=0.01", "press left depth=0.04"])[
                "flaws"
            ]
        )

    def test_splice(self):
        old = ["grasp left block", "lift left", "wait"]

        def edit(i, x, y):
            return dict(at=i, remove=x, insert=y)

        def apply(edits):
            return r.splice(HAND, old, dict(edits=edits, reason="adjust"))

        self.assertEqual(
            apply([edit(1, ["lift left"], ["lift left z=0.077"])])[1], "lift left z=0.077"
        )
        self.assertEqual(
            apply([edit(1, [], ["wait"]), edit(2, ["wait"], [])]), [old[0], old[2], old[1]]
        )
        with self.assertRaises(ValueError):
            apply([edit(1, ["wait"], [])])
        with self.assertRaises(ValueError):
            apply([edit(1, [], ["wait"]), edit(0, [], ["wait"])])
        with self.assertRaises(ValueError):
            r.verify_ast(HAND, old, old[:-1], [])

    def test_runtime(self):
        env = MagicMock()
        env.plan_success = True
        env.robot.get_left_ee_pose.return_value = [0, 0, 0.9, 1, 0, 0, 0]
        env.grasp_actor.return_value = (
            "left",
            [SimpleNamespace(target_pose=[0, 0, 1, 1, 0, 0, 0])],
        )
        env.move_by_displacement.side_effect = lambda a, **kw: (a, [])
        env.move_to_pose.side_effect = lambda a, p: (a, [])
        env.open_gripper.return_value = ("left", [])

        def execute(task, line):
            node = ast.parse(sk.compile_plan(task, [line])).body[0].body[0].value
            return runtime.evaluate(env, task, node, str)

        execute(HAND, "grasp left block pre=0.061 depth=0.009 pos=0.12")
        self.assertEqual(env.grasp_actor.call_args.kwargs["grasp_dis"], 0.009)
        execute(HAND, "rotate left yaw=0.3")
        self.assertAlmostEqual(np.linalg.norm(env.move_to_pose.call_args.args[1][3:]), 1.0)
        execute(HAND, "move_to left x=0.1 y=-0.1 z=1")
        self.assertEqual(env.move_to_pose.call_args.args[1][:3], [0.1, -0.1, 1])
        execute(DUAL, "lift left z=0.12 & lift right z=0.07")
        self.assertEqual(len(env.move.call_args.args), 2)
        execute(BELL, "approach left bell")
        execute(BELL, "align left x=0.015")
        execute(BELL, "press left depth=0.04")
        self.assertEqual(env.move_to_pose.call_args.args[1][:3], [0.015, 0, 0.96])
        execute(HAND, "wait cycles=2")
        env.delay.assert_called_once_with(2, save_freq=-1)
        action = SimpleNamespace(target_pose=[0, 0, 1, 1, 0, 0, 0], action="move")
        with patch.object(runtime.v2_runtime, "place", return_value=("left", [action])):
            execute(HAND, "place left block exchange y=-0.03")
            self.assertEqual(action.target_pose[1], -0.03)
            self.assertTrue(env.open_gripper.called)

    def test_smooth(self):
        path = settle(dict(status="Success", position=np.array([[0.0, 0.4], [1.0, 0.0]])))
        self.assertLessEqual(abs(np.diff(path["position"], axis=0)).max(), 0.0100001)
        self.assertTrue(np.allclose(path["velocity"][[0, -1]], 0))
        self.assertTrue(np.allclose(path["position"][-25:], [1.0, 0.0]))

    def test_four(self):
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
                self.assertEqual(kw["vision"], d.name in ("V9_2", "Direct_2"))
                if (d / "menu.json").exists():
                    option = c.read(d / "menu.json")[0]
                    return json.dumps(dict(id=0, change=option["change"], why=option["why"]))
                self.assertTrue(d.name.startswith("Direct"))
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
                self.assertEqual((api.call_count, execute.call_count), (5, 6))
            rp.report(root)
            self.assertEqual(c.read(root / "summary.json")["completed"], 4)
            for mode in MODES:
                folder = root / "click_bell_17" / (MODES[mode] + "_2")
                self.assertEqual((folder / "menu.json").exists(), mode.startswith("V9"))
                self.assertEqual(
                    c.read(folder / "feedback.json").get("alarm") is not None, mode in r.VISUAL
                )

    def test_rejection_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            previous = case / "initial"
            previous.mkdir()

            def fake(*a, **kw):
                return {"steps": ["grasp left red_block pre=[0.025,0.16]"]}

            with patch.object(r.b.v2_model, "ask", side_effect=fake), self.assertRaises(ValueError):
                r.generate(HAND, 17, previous, "Direct", 1, [], [])
            rejected = c.read(previous / "rejected.json")
            self.assertEqual(rejected["error"], "Invalid object")
            h, log, images = r.context(
                HAND, [dict(folder="initial", steps=None)], case / "Direct_2", True
            )
            self.assertEqual(log["prior"], [rejected])
            self.assertEqual((h, images), ([[]], []))

    def test_reference_program(self):
        old = ["wait", "open_gripper left", "open_gripper right"]

        def apply(seq):
            return r.splice(HAND, old, dict(program=seq, reason="reorder"))

        self.assertEqual(
            apply([2, 1, "wait cycles=3"]),
            ["open_gripper right", "open_gripper left", "wait cycles=3"],
        )
        for seq in ([True], [-1], [3], [0, 1, 2], [0] * 10):
            with self.assertRaises(ValueError):
                apply(seq)
        self.assertIn("replace", r.menu_grammar([dict(why="replace", change="param")]))
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            c.write(case / "initial" / "draft.json", old)
            h, _, _ = r.context(
                HAND,
                [dict(folder=f, steps=None) for f in ("initial", "Direct_2")],
                case / "Direct_3",
                False,
            )
            self.assertEqual(h[-1], old)

    def test_grammar(self):
        from .grammar import grammar

        for task in sk.GOAL:
            self.assertIn("root ::= ", grammar(task, []))
            self.assertIn("ref ::= ", grammar(task, ["wait"]))
            self.assertNotIn("pre=[", sk.card(task))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "official", return_value='{"steps":["wait"],"reason":"settle"}') as api,
        ):
            d = Path(tmp) / "initial"
            d.mkdir()
            c.setup()
            with (
                patch.object(e.v8.v2_model, "MODEL", e.MODEL),
                patch.object(e.v8.v2_model, "ENDPOINT", e.URL),
            ):
                r.generate(HAND, 17, d, "Direct", 1, [], [])
            self.assertNotIn("response_format", api.call_args.kwargs)
            self.assertIn("grammar", api.call_args.kwargs["extra_body"])
