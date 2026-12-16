"""One supervised worker per scene. Durable ledger before sending a request or executing code."""

import difflib
import json
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from unittest.mock import patch

from cv_homework import course7 as base
from cv_homework import course8 as v8
from cv_homework import run_agent as agent
from cv_homework.course8_qwen4 import MODEL, URL
from cv_homework.v2_skills import compile_plan

from .common import (
    GEN_TIMEOUT,
    MODES,
    OUT,
    SIM_TIMEOUT,
    SPLIT,
    case_dir,
    read,
    sequence,
    sha,
    stack,
    todo,
    trial_dir,
    v9,
    verify,
    write,
)

STOP = False


def stop(*_):
    global STOP
    STOP = True


def stage(case, what, limit, folder):
    write(case / "phase.json", dict(stage=what, start=time.time(), limit=limit, folder=folder.name))


def check_reset(folder, record, reference=None):
    if not record.get("setup_finished") or set(record.get("initial_frames", {})) != set(base.VIEWS):
        raise RuntimeError("Environment or cameras unavailable")
    h = {c: sha(folder / f) for c, f in record["initial_frames"].items()}
    if reference is not None and reference != h:
        raise RuntimeError("Initial RGB mismatch")
    write(folder / "reset.json", h)
    return h


def execute(task, seed, d, code, probe=False):
    with patch.object(agent, "CAMERAS", base.VIEWS), base.adapters(), base.smooth():
        return agent.execute(task, code, seed, d, probe=probe)


def observe(task, seed, case):
    d = case / "observation"
    d.mkdir(exist_ok=True)
    if not (d / "reset.json").exists():
        stage(case, "observe", SIM_TIMEOUT, d)
        r = execute(task, seed, d, "", True)
        check_reset(d, r)
    r = read(d / "execution.json")
    check_reset(d, r, read(d / "reset.json"))
    return [d / r["initial_frames"][k] for k in ("cam_head", "cam_left_wrist")]


def logs(d):
    path = d / "api_calls.jsonl"
    events = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


class UncertainRequest(Exception):
    pass


@contextmanager
def once(d):
    original = agent.structured_call

    def call(messages, **kwargs):
        reply = d / "raw.json"
        if reply.exists():
            return read(reply)["text"]
        token = d / "request.lock"
        if token.exists() or logs(d):
            raise UncertainRequest("Unconfirmed model response, budget consumed")
        with token.open("x") as f:
            f.write(str(time.time()))
            f.flush()
            os.fsync(f.fileno())
        raw = original(messages, **kwargs)
        write(reply, dict(text=raw))
        return raw

    with patch.object(agent, "structured_call", call):
        yield


def feedback(task, d, mode, seq, initial):
    if not seq or mode == "Resample":
        return None, initial
    prior = seq[-1]
    src = d.parent / prior["folder"]
    if not prior["steps"] or not (src / "execution.json").exists():
        return dict(success=False, error=prior["status"]), []
    return v9.review(task, prior["steps"], src, read(src / "execution.json"), MODES[mode], d)


def generate(task, seed, d, mode, k, seq, images):
    history = [t["steps"] for t in seq]
    log, refs = feedback(task, d, mode, seq, images)
    if log is not None:
        write(d / "feedback.json", log)
    with once(d):
        if mode == "Resample" and k > 1:
            # Use only the common initial observation even if the initial candidate was invalid.
            from cv_homework.course8_qwen4 import local_call

            def call(*args, **kwargs):
                return local_call(*args, **kwargs, temperature=v9.TEMP, seed=seed * 10 + k)

            with patch.object(agent, "official_call", call):
                return v8.generate(task, d, refs, [], None)
        return v9.generate(task, d, refs, history, log)


def finish(d, status, steps=None, sim=0.0, error=None):
    events = logs(d)
    requests = [x for x in events if x.get("event") == "request_started"]
    if len(requests) > 1:
        raise RuntimeError("Request ledger violation")
    latest = events[-1] if events else {}
    usage = latest.get("token_usage", {}) or {}
    cost = read(d / "cost.json") if (d / "cost.json").exists() else {}
    row = dict(
        folder=d.name,
        status=status,
        success=status == "success",
        steps=steps,
        calls=int(bool(requests or (d / "request.lock").exists())),
        images=latest.get("image_count", cost.get("images", 0)),
        sent=int(bool(requests)),
        returned=int(latest.get("event") == "request_finished"),
        request=latest.get("event", "unknown"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
        model_s=latest.get("elapsed_seconds", cost.get("seconds", 0)),
        sim_s=sim,
        search_s=read(d / "search_time.json") if (d / "search_time.json").exists() else 0.0,
        error=error,
        ended=time.time(),
    )
    write(d / "result.json", row)
    print("COMMIT", d, status, flush=True)
    return row


def attempt(task, seed, mode, k, images):
    case = case_dir(task, seed)
    d = trial_dir(case, mode, k)
    d.mkdir(exist_ok=True)
    if (d / "result.json").exists():
        return read(d / "result.json")
    seq, _ = sequence(case, mode)
    assert len(seq) + 1 == k
    ready = d / "submitted.json"
    if not ready.exists():
        stage(case, "generate", GEN_TIMEOUT, d)
        try:
            steps, code = generate(task, seed, d, mode, k, seq, images)
        except Exception as exc:
            traceback.print_exc()
            if not (d / "request.lock").exists() and not logs(d):
                raise
            status = "invalid_candidate"
            if isinstance(exc, agent.OutputTruncatedError):
                status = "output_truncated"
            elif isinstance(exc, UncertainRequest):
                status = "interrupted_request"
            elif "timeout" in type(exc).__name__.lower():
                status = "request_timeout"
            elif any(x.get("event") == "request_failed" for x in logs(d)):
                status = "request_failed"
            elif not (d / "raw.json").exists():
                status = "interrupted_request"
            elif isinstance(exc, (OSError, RuntimeError)):
                raise
            return finish(d, status, error=type(exc).__name__)
        if seq:
            p = case / seq[-1]["folder"] / "policy.py"
            before = p.read_text() if p.exists() else ""
            write(
                d / "change.diff",
                "".join(difflib.unified_diff(before.splitlines(True), code.splitlines(True))),
            )
        write(ready, dict(steps=steps, sha=sha(d / "policy.py"), sample_seed=seed * 10 + k))
    candidate = read(ready)
    steps = candidate["steps"]
    code = compile_plan(task, steps)
    if (d / "policy.py").read_text() != code or candidate["sha"] != sha(d / "policy.py"):
        raise RuntimeError("Candidate changed after submission")
    if STOP and not (d / "sim.started").exists():
        return None
    stage(case, "simulate", SIM_TIMEOUT, d)
    if (d / "execution.json").exists():
        rec = read(d / "execution.json")
    elif (d / "sim.started").exists():
        return finish(d, "interrupted_execution", steps)
    else:
        write(d / "sim.started", dict(start=time.time()))
        rec = execute(task, seed, d, code)
    if not rec.get("setup_finished"):
        # No action was possible. Retry only infrastructure setup, never generation.
        (d / "execution.json").rename(d / f"setup_failure_{time.time_ns()}.json")
        (d / "sim.started").unlink(missing_ok=True)
        raise RuntimeError("Simulation setup failed")
    check_reset(d, rec, read(case / "observation/reset.json"))
    if rec["seed"] != seed:
        raise RuntimeError("Seed mismatch")
    return finish(d, rec["failure_category"], steps, rec["elapsed_seconds"])


def run(task, seed, modes):
    if seed not in SPLIT.get(task, []) or not set(modes) <= MODES.keys():
        raise ValueError("Unknown test scene or method")
    verify()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    case = case_dir(task, seed)
    case.mkdir(exist_ok=True)
    with (
        stack.bind(),
        patch.object(v8.v2_model, "MODEL", MODEL),
        patch.object(v8.v2_model, "ENDPOINT", URL),
        patch.object(agent, "save", write),
    ):
        images = observe(task, seed, case)
        while not STOP and not (OUT / "stop").exists():
            job = todo(task, seed, modes)
            if not job:
                break
            mode, k = job
            result = attempt(task, seed, mode, k, images)
            if result and result["status"] in (
                "request_failed",
                "interrupted_request",
                "request_timeout",
            ):
                raise RuntimeError("Request failed and was charged. Check service before resuming.")
        stage(case, "idle", 0, case)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
