import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from . import cli, stack
from . import common as c
from . import engine as e
from . import report as rep


class Batch(unittest.TestCase):
    def test_select(self):
        a = SimpleNamespace(tasks=None, methods=["V9 Ours", "NoVision"], scenes=["1-2"], seeds=None)
        pool, modes = cli.select(a)
        self.assertEqual((len(pool), modes), (8, ["V9-no-vision", "V9"]))
        a.scenes = None
        a.seeds = ["503"]
        with self.assertRaises(ValueError):
            cli.select(a)

    def test_stats(self):
        self.assertEqual(rep.exact(6, 0), 0.03125)
        self.assertEqual(rep.exact(0, 0), 1)
        self.assertEqual(rep.estimate([[]], True), (None, None, None))
        self.assertAlmostEqual(rep.estimate([[1], [0, 0]], macro=True)[0], 0.5)
        self.assertEqual(rep.wilson(0, 0), (None, None))
        self.assertGreater(rep.wilson(0, 20)[1], 0.15)

    def test_cache(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(e.agent, "structured_call", return_value="{}") as api,
        ):
            d = Path(tmp)
            with e.once(d):
                self.assertEqual(e.agent.structured_call([]), "{}")
                self.assertEqual(e.agent.structured_call([]), "{}")
            self.assertEqual(api.call_count, 1)
            other = d / "other"
            other.mkdir()
            (other / "request.lock").touch()
            with e.once(other), self.assertRaises(e.UncertainRequest):
                e.agent.structured_call([])

    def test_stack(self):
        with stack.bind():
            for op in stack.OPS:
                e.compile_plan(stack.TASK, [op])
            old = ["grasp_right_green"]
            g = stack.hints(stack.TASK, [old], {}, "Ours")
            self.assertEqual(
                g["first_conflict"], stack.analyze(stack.TASK, old)["issues"][0]["index"]
            )
            self.assertTrue(stack.graph(stack.TASK, old + ["grasp_left_green"])["flaws"])
            e.v9.s.search(stack.TASK, [old], {})

    def test_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = "click_bell"
            split = {task: [17]}
            case = root / f"{task}_17"
            modes = list(c.MODES)
            c.write(root / "protocol.json", dict(seeds=split, modes=modes))

            def sim(task, seed, d, code, probe=False):
                frames = {v: v + ".png" for v in e.base.VIEWS}
                for p in frames.values():
                    cv2.imwrite(str(d / p), np.zeros((120, 160, 3), np.uint8))
                events = (
                    []
                    if probe
                    else [
                        dict(
                            index=0, before=frames, after=frames, action="move", move_returned=True
                        )
                    ]
                )
                r = dict(
                    seed=seed,
                    setup_finished=True,
                    initial_frames=frames,
                    final_frames=frames,
                    events=events,
                    failure_category="success" if d.name == "V9_2" else "task_failure",
                    elapsed_seconds=2.0,
                )
                c.write(d / "execution.json", r)
                return r

            def model(messages, **kwargs):
                d = e.agent.API_LOG.parent
                e.agent.api_event(dict(event="request_started"))
                e.agent.api_event(
                    dict(
                        event="request_finished",
                        elapsed_seconds=0.5,
                        image_count=2 if kwargs["vision"] else 0,
                    )
                )
                if (d / "menu.json").exists() and c.read(d / "menu.json"):
                    option = c.read(d / "menu.json")[0]
                    return json.dumps(dict(id=0, why=option["why"], change=option["change"]))
                if d.name.startswith("Ours"):
                    return json.dumps(dict(start=1, delete=1, insert=["down_left_short"]))
                return json.dumps(dict(steps=["approach_left", "down_left"]))

            c.setup()
            with (
                patch.object(c, "OUT", root),
                patch.object(e, "OUT", root),
                patch.object(e, "SPLIT", split),
                patch.object(e, "verify"),
                patch.object(signal, "signal"),
                patch.object(e, "execute", side_effect=sim) as mocksim,
                patch.object(e.agent, "structured_call", side_effect=model) as api,
            ):
                e.run(task, 17, ["B2"])
                e.run(task, 17, modes)
                e.run(task, 17, modes)
                self.assertEqual(api.call_count, 12)
                self.assertEqual(mocksim.call_count, 13)
                self.assertIsNone(c.todo(task, 17, modes))
                rep.report(root)
                data = c.read(root / "summary.json")
                self.assertEqual(data["completed"], 7)
                self.assertEqual(data["physical_cost"]["calls"], 12)
                self.assertEqual(data["outcomes"], dict(success=1, task_failure=11))
                self.assertEqual(data["pairs"][0]["wins"], 1)
                self.assertTrue((case / "trajectory.html").exists())
                self.assertFalse((case / "Resample_2/feedback.json").exists())
                self.assertEqual(c.read(case / "NoVision_2/result.json")["images"], 0)
                self.assertEqual(c.read(case / "V9_2/result.json")["images"], 2)
                self.assertTrue((case / "V9_2/verified.json").exists())

    def test_inference_options(self):
        c.setup()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("openai.OpenAI") as client,
            stack.bind(),
            patch.object(e.v8.v2_model, "MODEL", e.MODEL),
            patch.object(e.v8.v2_model, "ENDPOINT", e.URL),
        ):
            d = Path(tmp) / "click_bell_17" / "B2_2"
            d.mkdir(parents=True)
            api = client.return_value.chat.completions.create
            api.return_value = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"steps":["approach_left"]}'),
                    )
                ]
            )
            e.v9.generate("click_bell", d, [], [["approach_right"]], {"success": False})
            self.assertEqual(api.call_count, 1)
            kwargs = api.call_args.kwargs
            self.assertEqual(kwargs["temperature"], 0.35)
            self.assertEqual(kwargs["seed"], 172)
            self.assertEqual(kwargs["max_tokens"], 512)
            self.assertFalse(kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(kwargs["model"], e.MODEL)
            self.assertEqual(client.call_args.kwargs["base_url"], e.URL)

    def test_reset_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rec = dict(setup_finished=True, initial_frames={v: v + ".png" for v in e.base.VIEWS})
            for file in rec["initial_frames"].values():
                (d / file).write_bytes(b"example")
            h = e.check_reset(d, rec)
            (d / "cam_right_wrist.png").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "RGB mismatch"):
                e.check_reset(d, rec, h)
