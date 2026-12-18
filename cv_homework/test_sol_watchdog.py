import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from cv_homework import sol_watchdog as w


class Guard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.meta = {"start": 1}
        self.state = {"attempts": 0}
        self.calls = self.root / "case" / "initial" / "api_calls.jsonl"
        self.calls.parent.mkdir(parents=True)
        self.calls.parent.parent.joinpath("worker.log").touch()

    def action(self, now=100, good=True, held=False):
        return w.decision(self.root, self.state, now, good, held, "s", self.meta, 0)[0]

    def test_lock(self):
        with (self.root / ".lock").open("a") as f:
            self.assertTrue(w.lock(f))
            self.assertTrue(w.busy(self.root))
            self.assertEqual(self.action(500, held=True), "wait")
        self.assertFalse(w.busy(self.root))

    def test_interrupted(self):
        self.meta.update(interrupted=True)
        self.assertEqual(self.action(), "stop")

    def test_stop(self):
        for name in ["stop", w.STOP]:
            (self.root / name).touch()
            self.assertEqual(self.action(), "stop")
            (self.root / name).unlink()

    def test_complete(self):
        self.meta.update(end=1)
        (self.root / "progress.log").write_text("scenes=80/80 groups=320/320")
        self.assertEqual(self.action(), "stop")

    def test_backoff_resource_budget(self):
        self.calls.write_text(json.dumps(dict(event="request_failed", status_code=429)))
        self.assertEqual(self.action(), "wait")
        self.assertEqual(self.action(279), "wait")
        self.assertEqual(self.action(280, False), "wait")
        self.assertEqual(self.action(281), "resume")
        self.state["attempts"] = 4
        self.assertEqual(self.action(50000), "stop")

    def test_auth(self):
        self.calls.write_text(json.dumps(dict(event="request_failed", status_code=401)))
        self.assertEqual(self.action(), "stop")

    def test_resume_fake_process(self):
        script = self.root / "fake.sh"
        script.write_text(
            '#!/bin/sh\nif [ "$1" = plan ]; then echo "Remaining scenes: 3"; else echo "$@" > "$0.args"; fi\n'
        )
        script.chmod(0o700)
        cfg = dict(
            model="gpt-6.1-sol",
            modes=list("abcd"),
            seeds={"task": list(range(80))},
            K=3,
        )
        w.save(self.root / "protocol.json", cfg)
        (self.root / "sessions").mkdir()
        w.save(
            self.root / "sessions/s.json",
            dict(
                start=1,
                scenes=[["task", i] for i in range(80)],
                methods=cfg["modes"],
                gpu="0",
                python="/usr/bin/python3",
            ),
        )
        (self.root / "progress.log").touch()
        w.save(self.root / "watchdog.json", dict(session="s.json", due=1, attempts=0))
        procs = []
        popen = w.subprocess.Popen

        def record(*a, **k):
            proc = popen(*a, **k)
            if k.get("start_new_session"):
                procs.append(proc)
            return proc

        def tick(_):
            procs[0].wait()
            (self.root / w.STOP).touch()

        with (
            patch.multiple(
                w,
                OUT=self.root,
                BASE=self.root / "case",
                RUN=script,
                health=lambda _: (True, "test"),
            ),
            patch.object(w.time, "sleep", tick),
            patch.object(w.subprocess, "Popen", record),
        ):
            w.monitor()
        self.assertEqual(len(procs), 1)
        self.assertEqual(
            Path(str(script) + ".args").read_text().strip(), "run --interval 30"
        )
