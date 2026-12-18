"""One coordinator, isolated frozen workers. Parallelism is across scenes only."""

import argparse
import os
import signal
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from unittest.mock import patch

from cv_homework.eval80 import cli
from cv_homework.eval80 import common as c
from cv_homework.eval80 import report as rp
from cv_homework.final7 import run


def dispatch(pending, modes, fd, workers, interval, start, pool):
    root = cli.OUT
    jobs = iter(pending)
    running = {}

    def stopped():
        return cli.stop or (root / "stop").exists()

    def progress():
        labels = []
        for t, n in running.values():
            phase = c.case_dir(t, n) / "phase.json"
            row = c.read(phase) if phase.exists() else {}
            labels.append(f"{n} {row.get('folder', '')} {row.get('stage', 'boot')}")
        cli.print_state(pool, modes, start, " | ".join(labels))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            deadline = time.monotonic()
            while True:
                while len(running) < workers and not stopped():
                    job = next(jobs, None)
                    if job is None:
                        break
                    f = executor.submit(
                        cli.supervise, *job, modes, fd, interval, lambda *_: None
                    )
                    running[f] = job
                if not running:
                    break
                done, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                for f in done:
                    job = running.pop(f)
                    f.result()
                    if not stopped() and c.todo(*job, modes):
                        raise RuntimeError(f"Incomplete scene {job}")
                if time.monotonic() >= deadline:
                    progress()
                    deadline = time.monotonic() + interval
        except BaseException:
            (root / "stop").touch()
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    root = cli.OUT
    cfg = cli.verify()
    modes = list(cli.MODES)
    pool = [(t, n) for t, seeds in cfg["seeds"].items() for n in seeds]
    with cli.exclusive() as fd:
        if not (root / "protocol.json").exists():
            raise RuntimeError("Existing final7 run required")
        cli.verify()
        pending = [j for j in pool if c.todo(*j, modes)]
        print("Pending", len(pending), "first", pending[:2], "workers", args.workers)
        cli.print_state(pool, modes)
        if args.action == "plan" or not pending:
            return
        cli.check_server()
        signal.signal(signal.SIGTERM, cli.interrupt)
        signal.signal(signal.SIGINT, cli.interrupt)
        (root / "stop").unlink(missing_ok=True)
        start = time.time()
        session = root / "sessions" / f"{time.time_ns()}.json"
        info = {
            "start": start,
            "scenes": pending,
            "modes": modes,
            "workers": args.workers,
            "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        }
        c.write(session, info)
        try:
            dispatch(
                pending, modes, fd, args.workers, max(5, args.interval), start, pool
            )
        finally:
            interrupted = cli.stop or (root / "stop").exists()
            c.write(session, dict(info, end=time.time(), interrupted=interrupted))
            cli.print_state(
                pool, modes, start, "stopped" if interrupted else "session ended"
            )
            rp.report(root)
        if interrupted:
            raise SystemExit(130)


if __name__ == "__main__":
    with patch.object(cli, "main", main):
        run.main()
