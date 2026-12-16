"""Isolated development runner. Preserve V9 inference and frozen test80 code verbatim."""

import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import v9_suite as v
from .eval80 import cli
from .eval80 import common as c
from .eval80 import engine as e
from .v10_credit import METHODS, rank

ROOT = c.OUT.parent / "v10_dev"
SPLIT = {"handover_block": [701, 702], "stack_blocks_two": [703, 704]}
LOCK = Path(__file__).with_name("v10_frozen.json")
review_v9 = v.review
generate_v9 = v.generate


def protocol():
    c.verify()
    return dict(
        parent_protocol=c.sha(c.LOCK),
        source={f: c.sha(LOCK.with_name(f)) for f in ("v10_credit.py", "v10_dev.py")},
        methods=METHODS,
        seeds=SPLIT,
        K=c.K,
        menu=v.s.MENU,
        model=v.MODEL,
        ctx=131072,
        temperature=v.TEMP,
        thinking=False,
        server="llama.cpp cpu-moe, 12 threads, GPU0; local Q4_K_M + Q8_0 projector",
        baseline="same-history actual successful submissions, unexecuted candidates unknown",
        primary="paired physical recovery after shared first failure",
        advancement="Full strictly more recoveries than both V9 arms, no task regression vs either, at least one physical recovery on each task, no lower known Recall@6, complete budget audit",
    )


def check():
    # Parent verification must see the original global configuration.
    if c.read(LOCK) != protocol():
        raise ValueError("Protocol drift")
    if (ROOT / "protocol.json").exists() and c.read(ROOT / "protocol.json") != c.read(LOCK):
        raise ValueError("Output drift")


def review(task, steps, src, rec, mode, d):
    return review_v9(task, steps, src, rec, mode.split("_")[0], d)


def generate(task, d, images, hist, log):
    name = d.name.rsplit("_", 1)[0]
    method = next((m for m, folder in METHODS.items() if folder == name), None)
    if method in (None, "V9", "V9-no-vision"):
        return generate_v9(task, d, images, hist, log)
    scan = c.read(d / "scan.json") if (d / "scan.json").exists() else []

    def rerank(task, history, feedback):
        return rank(task, history, feedback, scan, method)

    # V9_* and NoVision_* retain the original menu prompt, selector and validation.
    with patch.object(v.s, "search", rerank):
        return generate_v9(task, d, images, hist, log)


def bind(ctx):
    for module in (c, e, cli):
        for k, value in dict(OUT=ROOT, MODES=METHODS, SPLIT=SPLIT).items():
            ctx.enter_context(patch.object(module, k, value))
    ctx.enter_context(patch.object(e, "verify", c.setup))
    ctx.enter_context(patch.object(v, "review", review))
    ctx.enter_context(patch.object(v, "generate", generate))


def main():
    action = sys.argv[1]
    if action == "freeze":
        if LOCK.exists() or ROOT.exists():
            raise RuntimeError("Already frozen")
        c.write(LOCK, protocol())
        return
    check()
    with ExitStack() as ctx:
        bind(ctx)
        if action == "worker":
            return e.run(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
        pool = [(task, seeds[i]) for i in range(2) for task, seeds in SPLIT.items()]
        modes = list(METHODS)
        if action == "status":
            return cli.print_state(pool, modes)
        if action != "run":
            raise ValueError(action)
        popen = subprocess.Popen

        def launch(args, *a, **kw):
            if "cv_homework.eval80.engine" in args:
                i = args.index("cv_homework.eval80.engine")
                args = [*args[:i], "cv_homework.v10_dev", "worker", *args[i + 1 :]]
            return popen(args, *a, **kw)

        with cli.exclusive() as fd, patch.object(subprocess, "Popen", launch):
            if not (ROOT / "protocol.json").exists():
                c.write(ROOT / "protocol.json", c.read(LOCK))
            (ROOT / "stop").unlink(missing_ok=True)
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, cli.interrupt)
            start = time.time()

            def progress(where):
                cli.print_state(pool, modes, start, where)

            for task, seed in pool:
                if cli.stop:
                    break
                if c.todo(task, seed, modes):
                    cli.check_server()
                    cli.supervise(task, seed, modes, fd, 45, progress)
            progress("end")
            if cli.stop:
                raise SystemExit(130)


if __name__ == "__main__":
    main()
