"""Direct editing only, common initial vocabulary, controlled repair inputs."""

import ast
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from cv_homework import course7 as b
from cv_homework import run_agent as agent
from cv_homework import v2_effects
from cv_homework import v9_search as s
from cv_homework import v9_suite as v
from cv_homework.course8_qwen4 import official
from cv_homework.eval80 import engine as e
from cv_homework.eval80.common import digest, read, write

from . import effects, skills
from . import guidance as gd
from .dependencies import graph
from .skills import BELL, DUAL, HAND, card, compile_plan, ensure, normalize, parse

MODES = {m: m for m in ["Contract", "NoArm", "NoGuard", "NoCause", "Full"]}
VISUAL = EXTENDED = set(MODES)


def compact(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)


def splice(task, old, obj, flip=False):
    if isinstance(obj, dict) and set(obj) == {"program", "reason"}:
        ensure(isinstance(obj["reason"], str) and obj["reason"].strip(), "Missing reason")
        items = obj["program"]
        ensure(type(items) == list and 1 <= len(items) <= 9, "Expected 1..9 steps")
        result = []
        for ref in items:
            if type(ref) == str:
                result.append(ref)
            else:
                ensure(type(ref) == int and 0 <= ref < len(old), "Bad step index")
                result.append(old[ref])
        new = normalize(task, result)
        if flip:
            new = gd.swap(task, new)
        ensure(new != old, "No change")
        verify_ast(task, old, new, s.edits(old, new))
        return new
    ensure(isinstance(obj, dict) and set(obj) == {"edits", "reason"}, "Expected edits and reason")
    ensure(isinstance(obj["reason"], str) and obj["reason"].strip(), "Missing reason")
    edits = obj["edits"]
    ensure(type(edits) == list and 1 <= len(edits) <= 9, "Expected 1..9 edits")
    result = []
    cursor = 0
    last = -1
    for p in edits:
        ensure(isinstance(p, dict) and set(p) == {"at", "remove", "insert"}, "Malformed edit")
        i, remove, insert = p["at"], p["remove"], p["insert"]
        ensure(
            type(i) == int and cursor <= i <= len(old) and i > last, "Unsorted or overlapping edits"
        )
        ensure(
            type(remove) == type(insert) == list and remove == old[i : i + len(remove)],
            "Original slice mismatch",
        )
        ensure(remove != insert, "Empty edit")
        result += old[cursor:i] + insert
        cursor = i + len(remove)
        last = i
    new = normalize(task, result + old[cursor:])
    if flip:
        new = gd.swap(task, new)
    ensure(new != old, "No change")
    verify_ast(task, old, new, s.edits(old, new))
    return new


def verify_ast(task, old, new, edits):
    ensure(s.apply(old, edits) == new, "Patch replay mismatch")

    def statements(seq):
        return [ast.dump(x) for x in ast.parse(compile_plan(task, seq)).body[0].body] if seq else []

    patch_ast = [dict(p, insert=statements(p["insert"])) for p in edits]
    ensure(s.apply(statements(old), patch_ast) == statements(new), "AST patch mismatch")


def context(task, seq, d, visual, contract=False):
    history = []
    failures = []
    base = None
    for t in seq:
        source = d.parent / t["folder"]
        draft = source / "draft.json"
        plan = t["steps"] or (read(draft) if draft.exists() else [])
        if plan:
            base = t
        history.append(plan or (history[-1] if history else []))
        err = source / "rejected.json"
        failures.append(read(err) if err.exists() else "failed")
    old = history[-1] if history else []
    log = {}
    images = []
    if not seq:
        return history, log, images
    src = d.parent / (base or seq[-1])["folder"]
    if base and base["steps"] and (src / "execution.json").exists():
        rec = read(src / "execution.json")
        if visual:
            catalog = {}
            for token in old:
                ops = parse(task, token)
                op = ops[0]
                catalog[token] = SimpleNamespace(
                    verb=op.verb,
                    arm=op.arm if len(ops) == 1 else "both",
                    effect=" / ".join(x.effect for x in ops),
                )
            original = b.expected

            def expected(t, steps, i):
                if (t == HAND and catalog[steps[i]].verb in ("open", "grasp")) or t == DUAL:
                    return original(t, steps, i)
                return catalog[steps[i]].effect

            with (
                patch.object(b, "catalog", lambda _: catalog),
                patch.object(b, "expected", expected),
                patch.object(v2_effects, "catalog", lambda _: catalog),
            ):
                log, images = b.review(task, old, src, rec, "Gate", d)
            if (d / "scan.json").exists():
                row = read(d / "scan.json")[-1]
                motion = row["features"].get("motion", {})
                log["image_plane_only"] = {**motion, "right_dy": row["features"].get("right_dy")}
            if contract:
                rows = effects.review(task, old, src, rec)
                write(d / "effects.json", rows)
                if rows:
                    idx = log.get("head_RGB_before_after_step", rows[-1]["step"])
                    alerted = next((row["step"] for row in rows if row["flag"]), None)
                    if alerted is not None and (not log.get("alarm") or alerted < idx):
                        idx = alerted
                        event = rec["events"][idx]
                        images = [src / event[k]["cam_head"] for k in ("before", "after")]
                        log["head_RGB_before_after_step"] = idx
                        for field in (
                            "expected",
                            "RGB_heuristics_unconfirmed",
                            "alarm",
                            "image_plane_only",
                        ):
                            log.pop(field, None)
                    log["visual_contract"] = [r for r in rows if r["step"] == idx]
                    log["caution"] = (
                        "RGB hypotheses only; no depth/contact. Color proxies may be wrong."
                    )
        else:
            log = b.feedback(rec)
        stop = next((i for i, ok in log["moves"] if ok is False), None)
        if stop is not None:
            log["motion_stop"] = stop
            log["moves"] = [m for m in log["moves"] if m[0] <= stop]
            log["warning"] = (
                "Later commands unverified. Check upstream grasp and approach, not only endpoint."
            )
    log["prior"] = failures
    if old:
        g = graph(task, old)
        log.update(issues=g["flaws"], risks=g["risks"], links=g["links"])
    write(d / "feedback.json", log)
    return history, log, images


def prompt(task, history, log, extended, images):
    pre = skills.repair_card(task, extended) if history else card(task)
    if not history:
        side = b.v2_model.circle_side(images[0]) if task == BELL else None
        return (
            pre
            + (
                " Image-plane sides (uncertain, not reachability): " + compact(log["side"])
                if log.get("side")
                else ""
            )
            + "\nInitial head and left wrist RGB. "
            + (f"Circle hint {side}. " if side else "")
            + 'Return JSON only {"steps":["skill ARM ...", "..."],"reason":"brief"} with a complete program.'
        )
    old = history[-1]
    state = {
        "previous": history[:-1],
        "current": dict(enumerate(old)),
        "evidence": log,
        "remaining": 3 - len(history),
    }
    intro = "\nAll prior attempts failed. moves=[index,return]; true does not prove success. Links=[producer,consumer,fact]. Keep working actions. "
    if old:
        rule = (
            'Return JSON only {"program":[...],"reason":"brief"}. Build the corrected full sequence (1..9 items). '
            "An integer copies one zero-based current step. A string writes a complete new skill command including any changed numeric arguments. Omit indices to delete, reorder to move. Correct all conflicts."
        )
    else:
        rule = "No parseable draft. Return JSON only with steps (complete array of instruction strings) and reason."
    text = pre + intro + rule + "\n" + compact(state)
    if len(text) > 6000:
        # Identical budget. Keep full state on disk. Compress redundant history before any evidence.
        state["previous"] = [s.edits(old, h) for h in history[:-1]]
        text = pre + intro + rule + "\n" + compact(state)
    if len(text) > 6000:
        state.pop("previous", None)
        state["current"] = old
        state["evidence"] = dict(log)
        for key in ["image_plane_only", "risks", "expected", "RGB_heuristics_unconfirmed", "links"]:
            text = pre + intro + rule + chr(10) + compact(state)
            if len(text) <= 6000:
                break
            state["evidence"].pop(key, None)
        text = pre + intro + rule + chr(10) + compact(state)
        if len(text) > 6000:
            # Keep full action vocabulary and indices, compact parameter descriptions.
            pre = pre.replace(" default ", "=").replace(" required", "!").replace(" ARM", " A")
            pre = chr(10).join(
                line.split(": ")[0] if line.split(" ")[0] in skills.R else line
                for line in pre.splitlines()
            )
            text = pre + intro + rule + chr(10) + compact(state)
    if len(text) > 6000:
        # Preserve the current program, action vocabulary and error focus under the same cap.
        evidence = state["evidence"]
        for field in ("prior", "caution", "warning", "avoid", "runs", "moves", "issues"):
            evidence.pop(field, None)
            text = pre + intro + rule + chr(10) + compact(state)
            if len(text) <= 6000:
                break
    ensure(len(text) <= 6000, "Prompt exceeds budget")
    return text


def generate(task, seed, d, mode, k, seq, images):
    history, log, refs = context(task, seq, d, mode in VISUAL, mode in MODES)
    if not seq:
        refs = images
    old = history[-1] if history else []
    extended = bool(seq) and mode in EXTENDED
    records = []
    if seq:
        records = gd.augment(task, seq, d, mode, old, log)
        write(d / "feedback.json", log)
        if mode in gd.GUARD:
            write(d / "ledger.json", records)
    elif refs:
        log["side"] = gd.sides(task, refs[0])
        write(d / "initial_sides.json", log["side"])
    text = prompt(task, history, log, extended, refs)
    write(
        d / "input_scope.json",
        {
            "shared_initial": not seq,
            "extended": extended,
            "visual": bool(seq) and mode in VISUAL,
            "contract": bool(seq) and mode in MODES,
            "images": len(refs),
            "chars": len(text),
        },
    )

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
        flip = obj.pop("swap_arms", False)
        ensure(type(flip) == bool and (not flip or (old and mode in gd.ARM)), "Invalid arm swap")
        if old:
            steps = splice(task, old, obj, flip)
            edits = s.edits(old, steps)
            why = obj["reason"]
        else:
            steps = normalize(task, obj.get("steps"))
            edits = s.edits([], steps)
            why = obj.get("reason", "")
        if not extended:
            ensure(
                not any(o.name in skills.BASE for step in steps for o in parse(task, step)),
                "Unavailable skill",
            )
        if mode in gd.GUARD:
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
        return steps, code
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        write(
            d / "rejected.json",
            {"error": str(exc)[:100] if isinstance(exc, ValueError) else "Invalid response format"},
        )
        raise
