"""Top-level supervisor. Subprocess watchdog and single-writer run directory."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager

from . import engine
from .common import (
    LOCK,
    MODES,
    OUT,
    SPLIT,
    TASKS,
    K,
    case_dir,
    read,
    sequence,
    sha,
    todo,
    v9,
    verify,
    write,
)
from .report import report

stop = False


def split(items):
    return list(dict.fromkeys(p for x in items for p in x.split(",") if p))


def span(items):
    values = set()
    for item in split(items):
        pair = item.replace(":", "-").split("-")
        if len(pair) > 2 or not all(x.isdigit() for x in pair):
            raise ValueError("Invalid range " + item)
        left, right = int(pair[0]), int(pair[-1])
        if not 0 < left <= right <= 1000000:
            raise ValueError("Invalid range " + item)
        values.update(range(left, right + 1))
    return values


def select(args):
    tasks = TASKS if not args.tasks else split(args.tasks)
    alias = {
        "V9Ours": "V9",
        "V9-Ours": "V9",
        "NoVision": "V9-no-vision",
        "V9NoVision": "V9-no-vision",
        "V9 w/o Vision": "V9-no-vision",
        "V9 Ours": "V9",
        "V9_wo_Vision": "V9-no-vision",
    }
    wanted = list(MODES) if not args.methods else [alias.get(m, m) for m in split(args.methods)]
    if not set(tasks) <= set(TASKS) or not set(wanted) <= set(MODES):
        raise ValueError("Unknown tasks or methods. See --help.")
    modes = [m for m in MODES if m in wanted]
    pool = [(t, n) for t in tasks for n in SPLIT[t]]
    if args.scenes:
        ix = span(args.scenes)
        if not ix <= set(range(1, 21)):
            raise ValueError("Scene indices must be 1..20")
        pool = [(t, s) for t, s in pool if SPLIT[t].index(s) + 1 in ix]
    if args.seeds:
        seeds = span(args.seeds)
        if not seeds <= set(s for _, s in pool):
            raise ValueError("Seed outside selected frozen test ranges")
        pool = [x for x in pool if x[1] in seeds]
    if not pool or not modes:
        raise ValueError("Empty selection")
    return pool, modes


def gpu():
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return " ".join(
            f"{i}:{u}%/{int(m) / 1024:.1f}G"
            for i, u, m, _ in ([x.strip() for x in line.split(",")] for line in lines.splitlines())
        )
    except Exception:
        return "unavailable"


def check_server():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(v9.URL + "/models", timeout=8) as f:
            ids = [x["id"] for x in json.load(f)["data"]]
    except OSError as exc:
        raise RuntimeError(
            f"Qwen4 unavailable at {v9.URL}. Run on the service host or start serve-qwen4-local.sh. {exc}"
        ) from exc
    if v9.MODEL not in ids:
        raise RuntimeError("Wrong model on localhost:8001")
    with opener.open(v9.URL.removesuffix("/v1") + "/health", timeout=8) as f:
        if f.status != 200:
            raise RuntimeError("Model not ready")
    with opener.open(v9.URL.removesuffix("/v1") + "/props", timeout=8) as f:
        props = json.load(f)
    ctx = props.get("default_generation_settings", {}).get("n_ctx")
    if ctx != 131072:
        raise RuntimeError(f"Expected context 131072, got {ctx}")


def duration(t):
    n = int(t)
    return f"{n // 3600:02d}:{n // 60 % 60:02d}:{n % 60:02d}"


def state(pool, modes):
    scores = {m: [0, 0] for m in modes}
    done = 0
    for t, n in pool:
        case = case_dir(t, n)
        complete = True
        for m in modes:
            seq, ok = sequence(case, m)
            complete &= ok
            if ok:
                scores[m][0] += int(seq[-1]["success"])
                scores[m][1] += 1
        done += int(complete)
    return done, scores


def print_state(pool, modes, started=None, active=""):
    done, scores = state(pool, modes)
    count = sum(a[1] for a in scores.values())
    total = len(modes) * len(pool)
    rates = " ".join(f"{m}={w}/{n}({w / n:.1%})" if n else m + "=—" for m, (w, n) in scores.items())
    elapsed = time.time() - started if started else 0
    msg = (
        f"""{time.strftime("%F %T")} scenes={done}/{len(pool)} remaining={len(pool) - done} groups={count}/{total} remaining={total - count} {("elapsed=" + duration(elapsed)) if started else ""} {active}\n"""
        f"{rates}\nGPU index:util/memory {gpu()}"
    )
    print(msg, flush=True)
    if started:
        with (OUT / "progress.log").open("a") as f:
            f.write(msg + "\n")


def interrupt(*_):
    global stop
    stop = True
    print("Stopping after current submission. Rerun the same command to resume.", flush=True)


def supervise(t, n, modes, fd, tick, progress):
    case = case_dir(t, n)
    case.mkdir(exist_ok=True)
    phase = case / "phase.json"
    write(phase, dict(stage="boot", start=time.time(), limit=120, folder=""))
    with (case / "worker.log").open("a") as log:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "cv_homework.eval80.engine", t, str(n), *modes],
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(fd,),
        )
        last = 0
        try:
            while proc.poll() is None:
                if stop:
                    (OUT / "stop").touch()
                p = read(phase)
                elapsed = time.time() - p["start"]
                if p["limit"] and elapsed > p["limit"]:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    dest = case / p["folder"]
                    if (
                        p["stage"] in ("generate", "simulate")
                        and not (dest / "result.json").exists()
                    ):
                        if (
                            (dest / "execution.json").exists()
                            or ((dest / "submitted.json").exists() or (dest / "raw.json").exists())
                            and p["stage"] == "generate"
                        ):
                            raise RuntimeError(
                                "Watchdog interrupted commit. Resume to verify the persisted submission."
                            )
                        if (dest / "request.lock").exists():
                            steps = (
                                read(dest / "submitted.json")["steps"]
                                if (dest / "submitted.json").exists()
                                else None
                            )
                            engine.finish(
                                dest, p["stage"] + "_timeout", steps, elapsed if steps else 0.0
                            )
                    raise RuntimeError(f"{t}/{n} {p['stage']} watchdog expired")
                if time.monotonic() - last >= tick:
                    progress(f"{t}/{n} {p['folder']} {p['stage']} {elapsed:.0f}s")
                    last = time.monotonic()
                time.sleep(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Worker {proc.returncode}. Inspect {case}/worker.log and resume.")


@contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("An evaluation worker already holds the lock. Use status.")
        yield f.fileno()


def main():
    parser = argparse.ArgumentParser(description="Four-task frozen Qwen4 test. Rerun to resume.")
    parser.add_argument(
        "action", nargs="?", choices=["run", "plan", "status", "report", "check"], default="run"
    )
    parser.add_argument("--tasks", "--task", nargs="+", help=", ".join(TASKS))
    parser.add_argument("--methods", "--method", nargs="+", help=", ".join(MODES))
    rng = parser.add_mutually_exclusive_group()
    rng.add_argument("--seeds", "--seed-range", nargs="+", help="inclusive 81001-81080")
    rng.add_argument("--scenes", nargs="+", help="1-20 within each selected task")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    pool, modes = select(args)
    if args.action == "status":
        sessions = sorted((OUT / "sessions").glob("*.json"))
        if sessions:
            session = read(sessions[-1])
            print(
                "Latest session elapsed",
                duration(session.get("end", time.time()) - session["start"]),
            )
        print_state(pool, modes)
        return
    if args.action == "report":
        if not (OUT / "protocol.json").exists():
            raise RuntimeError("No test runs yet")
        with exclusive():
            report(OUT)
        return
    protocol = verify()
    print(f"{len(pool)} scenes × {len(modes)} methods | K={K} | {', '.join(modes)}")
    print("Test root", OUT, "\nProtocol SHA256", sha(LOCK))
    for t in TASKS:
        chosen = [n for task, n in pool if task == t]
        if chosen:
            print(t, chosen)
    pending = [(t, n) for t, n in pool if todo(t, n, modes)]
    print("Remaining scenes:", len(pending))
    if args.action == "plan":
        return
    if args.action == "check":
        check_server()
        print("Local Qwen4 ready.", gpu(), "SIM_GPU", os.environ.get("CUDA_VISIBLE_DEVICES"))
        return
    with exclusive() as fd:
        if pending:
            check_server()
        if not (OUT / "protocol.json").exists():
            write(OUT / "protocol.json", protocol)
        (OUT / "stop").unlink(missing_ok=True)
        started = time.time()
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        session_path = OUT / "sessions" / f"{time.time_ns()}.json"
        write(
            session_path,
            dict(
                start=started,
                scenes=pool,
                methods=modes,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                python=sys.executable,
            ),
        )

        def progress(active=""):
            print_state(pool, modes, started, active)

        try:
            for t, n in pending:
                if stop:
                    break
                supervise(t, n, modes, fd, max(5, args.interval), progress)
                if stop:
                    break
                report(OUT, light=True)
        finally:
            write(session_path, dict(read(session_path), end=time.time(), interrupted=stop))
            progress("stopped" if stop else "session ended")
            report(OUT)
            print("Report:", OUT / "index.html")
        if stop:
            raise SystemExit(130)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
