"""Seven arms, shared initial draw. Branch information is selected before prompting."""

import time
from contextlib import ExitStack
from unittest.mock import patch

from cv_homework import course7 as b
from cv_homework import run_agent as agent
from cv_homework import v9_search as s
from cv_homework import v9_suite as v
from cv_homework.aware import effects, skills
from cv_homework.aware import guidance as gd
from cv_homework.aware import repair as base
from cv_homework.aware.dependencies import graph
from cv_homework.aware.repair import splice, verify_ast
from cv_homework.aware.skills import compile_plan, ensure, normalize
from cv_homework.eval80 import engine as e
from cv_homework.eval80.common import digest, read, write
from cv_homework.p3 import evidence, semantic
from cv_homework.p3 import repair as p3

official = p3.official
MODES = {m: m for m in ("B1", "B2", "B3", "Resample", "P2", "P3Blind", "P3")}
GUIDED = {"P2", "P3Blind", "P3"}
SIGNED = {"P3Blind", "P3"}


def baseline(task, seq, d, mode):
    history, log, _ = base.context(task, seq, d, False, False)
    info = {
        k: v for k, v in log.items() if k in ("moves", "exception", "statement", "success", "prior")
    }
    refs = []
    if mode == "B3":
        last = seq[-1]
        src = d.parent / last["folder"]
        if last["steps"] and (src / "execution.json").exists():
            _, refs = b.review(task, last["steps"], src, read(src / "execution.json"), "B3", d)
    return history, info, refs


def prepare(task, seq, d, mode, images):
    if not seq or mode == "Resample":
        refs = images
        history = []
        records = []
        log = {"side": gd.sides(task, refs[0])}
        write(d / "initial_sides.json", log["side"])
        # Fresh generation receives exactly the shared initial prompt and observations.
        with patch.object(base, "card", lambda t: skills.repair_card(t, True)):
            text = base.prompt(task, [], log, True, refs)
    else:
        records = []
        with ExitStack() as ctx:
            if mode in ("B2", "B3"):
                history, log, refs = baseline(task, seq, d, mode)
            else:
                blind = mode == "P3Blind"
                if blind:
                    ctx.enter_context(patch.object(gd, "review", lambda *a: []))
                    ctx.enter_context(patch.object(gd, "sides", lambda *a: {}))
                elif mode == "P3":
                    ctx.enter_context(patch.object(effects, "review", evidence.checked))
                    ctx.enter_context(patch.object(gd, "review", evidence.checked))
                history, log, refs = base.context(task, seq, d, not blind, not blind)
                old = history[-1]
                if mode == "P2":
                    records = gd.augment(task, seq, d, "Full", old, log)
                else:
                    records = p3.augment(task, seq, d, old, log, "P3")
                if blind:
                    if "arms" in log:
                        for key in ("initial_image_side", "possible_crossings"):
                            log["arms"].pop(key, None)
                    if old and "motion_stop" not in log and log.get("moves"):
                        edges = evidence.workspace(task, old, log["moves"][-1][0])
                        if edges:
                            log["workspace"] = {
                                "possible_interference": edges,
                                "confidence": "uncertain; no collision measurement",
                            }
                    for key in (
                        "alarm",
                        "caution",
                        "visual_contract",
                        "image_plane_only",
                        "head_RGB_before_after_step",
                        "RGB_heuristics_unconfirmed",
                    ):
                        log.pop(key, None)
                write(d / "ledger.json", records)
        if mode in ("P3Blind", "B2") and refs:
            raise RuntimeError("Image boundary violation")
        write(d / "feedback.json", log)
        text = (p3.prompt if mode in SIGNED else base.prompt)(task, history, log, True, refs)
    write(
        d / "input_scope.json",
        {
            "method": mode if seq else "initial",
            "shared_initial": not seq,
            "extended": True,
            "visual": bool(seq and mode != "Resample" and refs),
            "images": len(refs),
            "chars": len(text),
            "prompt_hash": digest(text),
        },
    )
    if len(text) > 6000:
        raise RuntimeError("Prompt overflow")
    return history, records, text, refs


def generate(task, seed, d, mode, k, seq, images):
    history, records, text, refs = prepare(task, seq, d, mode, images)
    old = history[-1] if history else []

    def call(*args, **kwargs):
        return official(
            *args,
            **kwargs,
            temperature=v.TEMP,
            seed=seed * 10 + k,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    start = time.monotonic()
    try:
        with e.once(d), patch.object(agent, "official_call", call):
            obj = b.v2_model.ask(d, "model", text, refs)
    finally:
        write(d / "cost.json", {"images": len(refs), "seconds": time.monotonic() - start})
    try:
        if seq and mode in SIGNED:
            semantic.decode(obj)
        flip = obj.pop("swap_arms", False)
        ensure(type(flip) == bool and (not flip or (old and mode in GUIDED)), "Invalid arm swap")
        if old:
            steps = splice(task, old, obj, flip)
            edits = s.edits(old, steps)
            why = obj["reason"]
        else:
            steps = normalize(task, obj.get("steps"))
            edits = s.edits([], steps)
            why = obj.get("reason", "")
        if mode in GUIDED:
            stop = gd.rollback(records, steps)
            if stop is not None:
                write(d / "blocked.json", {"proposed": steps, "halt": stop})
                raise ValueError(f"Repeated failed prefix through {stop}; edit its prerequisites")
        write(d / "draft.json", steps)
        ensure(steps not in history, "Repeated program")
        g = graph(task, steps)
        write(d / "graph.json", g)
        hard = [f for f in g["flaws"] if f[0] < len(steps)]
        ensure(not hard, "Precondition violation")
        if old:
            ensure(not g["missing"], "Missing goal")
        verify_ast(task, old, steps, edits)
        code = compile_plan(task, steps, d)
        write(
            d / "verified.json",
            {
                "id": obj.get("id"),
                "reason": why,
                "swap_arms": flip,
                "patch": edits,
                "after": g,
                "prior_hash": digest(old),
                "actual_hash": digest(steps),
                "kind": "edit" if old else "generation",
            },
        )
        write(d / "steps.json", steps)
        write(d / "policy.py", code)
        if seq and mode in SIGNED:
            display = [semantic.translate(line) for line in steps]
            if (
                normalize(task, [semantic.translate(line, native=True) for line in display])
                != steps
            ):
                raise RuntimeError("Semantic round trip")
            write(
                d / "physical.json",
                {"semantic_steps": display, "changes": semantic.physical(task, old, steps)},
            )
        return steps, code
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        write(
            d / "rejected.json",
            {"error": str(exc)[:100] if isinstance(exc, ValueError) else "Invalid response format"},
        )
        raise
