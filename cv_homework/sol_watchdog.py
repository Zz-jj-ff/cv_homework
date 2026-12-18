"""External supervisor for the existing Sol test80 protocol. No model or simulator imports."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs/param_sol_test80"
RUN = BASE / "run_sol.sh"
DELAYS = (180, 600, 1200, 1800)
STOP = "watchdog.stop"


def load(path):
    return json.loads(path.read_text())


def tail(path):
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 8192))
        return f.read().decode(errors="replace")


def lock(f):
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def busy(root):
    with (root / ".lock").open("a") as f:
        return not lock(f)


def health(root):
    tmp = shutil.disk_usage("/tmp").free / 2**30
    pfs = shutil.disk_usage(root).free / 2**30
    gpu = "unknown"
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=pci.bus_id,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=7,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        bus, free = raw.strip().split(",")
        gpu = f"{bus}/{int(free)}MiB"
        good = bus.lower().endswith(":61:00.0") and int(free) >= 4096
    except (OSError, ValueError, subprocess.SubprocessError):
        good = False
    return (
        tmp >= 5 and pfs >= 20 and good,
        f"tmp={tmp:.1f}GiB pfs={pfs:.1f}GiB gpu0={gpu}",
    )


def last_error(root, start):
    # Only inspect the last active case, never log message bodies or credentials.
    cases = list(root.glob("*/worker.log"))
    if not cases:
        return "unknown", False
    logfile = max(cases, key=lambda f: f.stat().st_mtime)
    if logfile.stat().st_mtime < start:
        return "unknown", False
    text = tail(logfile)
    if any(
        x in text
        for x in (
            "Seed mismatch",
            "Candidate changed",
            "Protocol drift",
            "Run mismatch",
            "Reset mismatch",
        )
    ):
        return "integrity check", True
    calls = list(logfile.parent.glob("*/api_calls.jsonl"))
    if calls:
        p = max(calls, key=lambda f: f.stat().st_mtime)
        if p.stat().st_mtime >= start:
            try:
                event = json.loads(tail(p).splitlines()[-1])
                if event.get("event") == "request_failed":
                    code = event.get("status_code")
                    return f"API status={code}", code in (400, 401, 402, 403, 404, 422)
            except (ValueError, IndexError):
                pass
    errors = re.findall(r"^(\w*(?:Error|Exception)):", text, re.M)
    return logfile.parent.name + " " + (
        errors[-1] if errors else "unexpected exit"
    ), False


def decision(root, state, now, ok, held, session, meta, progress):
    if (root / STOP).exists() or (root / "stop").exists() or meta.get("interrupted"):
        return "stop", "operator or interrupt signal"
    if held:
        return (
            "wait",
            "active" if now - progress < 420 else "WARNING stale progress, lock held",
        )
    if state.get("session") != session:
        state.update(session=session, due=0)
    if (
        "end" in meta
        and "groups=320/320" in tail(root / "progress.log").split("scenes=")[-1]
    ):
        return "stop", "complete"
    reason, fatal = last_error(root, meta["start"])
    if fatal:
        return "stop", reason
    count = state.get("attempts", 0)
    if count >= len(DELAYS):
        return "stop", "restart budget exhausted"
    if not state.get("due"):
        state["due"] = now + DELAYS[count]
    if now < state["due"]:
        return "wait", f"{reason} backoff={int(state['due'] - now)}s"
    if not ok:
        return "wait", "resources below restart threshold"
    return "resume", reason


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def log(msg):
    line = time.strftime("%F %T ") + msg
    print(line, flush=True)
    with (OUT / "watchdog.log").open("a") as f:
        print(line, file=f)


def latest():
    return max((OUT / "sessions").glob("*.json"))


def monitor():
    cfg = load(OUT / "protocol.json")
    if (
        cfg["model"] != "gpt-6.1-sol"
        or cfg["K"] != 3
        or len(cfg["modes"]) != 4
        or sum(map(len, cfg["seeds"].values())) != 80
    ):
        raise RuntimeError("Unexpected Sol protocol")
    path = OUT / "watchdog.json"
    state = load(path) if path.exists() else {"attempts": 0}
    child = None
    while True:
        try:
            session = latest()
            meta = load(session)
            if (
                meta["methods"] != cfg["modes"]
                or meta["gpu"] != "0"
                or sorted(meta["scenes"])
                != sorted([k, i] for k, v in cfg["seeds"].items() for i in v)
            ):
                log("stop: session scope changed")
                return
            if child and child.poll() is not None:
                log(f"child exit={child.returncode}")
                child = None
            ok, resources = health(OUT)
            now = time.time()
            stamp = (OUT / "progress.log").stat().st_mtime
            active = busy(OUT) or child is not None
            action, msg = decision(
                OUT, state, now, ok, active, session.name, meta, stamp
            )
            log(
                f"{action} {msg} progress_age={int(now - stamp)}s restarts={state['attempts']}/4 {resources}"
            )
            save(path, state)
            if action == "stop":
                return
            if action == "resume":
                env = dict(
                    os.environ,
                    SIM_GPU="0",
                    ROBOTWIN_PYTHON="python",
                )
                plan = subprocess.run(
                    [RUN, "plan"],
                    cwd=BASE.parent,
                    env=env,
                    timeout=90,
                    capture_output=True,
                    text=True,
                )
                remaining = re.search(r"Remaining scenes: (\d+)", plan.stdout)
                if plan.returncode or not remaining:
                    log(
                        "stop: frozen plan check failed, run ./cv_homework/run_sol.sh plan"
                    )
                    return
                if int(remaining[1]) == 0:
                    log("stop: all scenes complete")
                    return
                if (
                    (OUT / STOP).exists()
                    or (OUT / "stop").exists()
                    or busy(OUT)
                    or latest() != session
                    or load(session).get("interrupted")
                ):
                    continue
                state.update(attempts=state["attempts"] + 1, due=0)
                save(path, state)
                with (BASE.parent / "sol_full.log").open("a") as f:
                    child = subprocess.Popen(
                        [RUN, "run", "--interval", "30"],
                        cwd=BASE.parent,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                log(f"resumed pid={child.pid} remaining={remaining[1]}")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            log("check failed: " + type(exc).__name__)
        time.sleep(60)


if __name__ == "__main__":
    with (OUT / "watchdog.lock").open("a") as guard:
        if not lock(guard):
            raise SystemExit("Watchdog already running")
        monitor()
