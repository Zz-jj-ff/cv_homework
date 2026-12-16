import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import v10_credit as r
from . import v10_dev as dev
from .eval80 import common as c
from .eval80 import engine as e


class TestCredit(unittest.TestCase):
    def test_paths(self):
        self.assertEqual(
            r.propagate(
                dict(
                    links=[[-1, 0, "free"], [0, 1, "held"], [1, 2, "order:a"], [0, 2, "held"]],
                    risks=[],
                ),
                2,
            ),
            {2: 1.0, 1: 0.45, 0: 0.8},
        )

    def test_missing(self):
        log = {"alarm": True, "head_RGB_before_after_step": 1}
        scan = [
            dict(
                index=1,
                features={"motion": {"tracked": 1}},
                components={"drift": 1.0, "no_change": 0.7},
            )
        ]
        self.assertEqual(r.confidence(log, scan), 0.0)
        old = [["approach_left", "down_left"]]
        base = r.BASE("click_bell", old, {})

        def keys(m):
            rows = r.rank("click_bell", old, log, scan, m, base)["candidates"]
            return [(x["steps"], x["score"]) for x in rows]

        self.assertEqual(keys("V10-Confidence"), keys("V9-no-vision"))
        self.assertEqual(keys("V10-Full"), keys("Code+Diversity"))

    def test_menu(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            c.setup()
            dev.bind(ctx)
            ctx.enter_context(c.stack.bind())
            ctx.enter_context(patch.object(e.v8.v2_model, "MODEL", e.MODEL))
            ctx.enter_context(patch.object(e.v8.v2_model, "ENDPOINT", e.URL))
            for task, old in [
                ("stack_blocks_two", ["grasp_left_red"]),
                ("handover_block", ["grasp_left"]),
            ]:
                for method, name in r.METHODS.items():
                    d = Path(tmp) / (task + "_17") / (name + "_2")
                    d.mkdir(parents=True)

                    def reply(*a, **kw):
                        menu = c.read(e.agent.API_LOG.parent / "menu.json")
                        self.assertLessEqual(len(menu), 6)
                        return json.dumps(dict(id=0, why=menu[0]["why"], change=menu[0]["change"]))

                    with patch.object(e.agent, "structured_call", side_effect=reply) as api:
                        steps, _ = dev.generate(task, d, [], [old], dict(success=False))
                    self.assertEqual(api.call_count, 1)
                    self.assertEqual(steps, c.read(d / "menu.json")[0]["steps"])
                    self.assertFalse(r.s.graph(task, steps)["flaws"])
                    if method.startswith("V10"):
                        self.assertIn("credit", c.read(d / "search.json"))
