"""Shared prompt inputs. Only V9 branches rank candidate programs."""

import ast
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from cv_homework import course7 as b
from cv_homework import run_agent as agent
from cv_homework import v2_effects
from cv_homework import v9_suite as v
from cv_homework.course8_qwen4 import official
from cv_homework.eval80 import engine as e
from cv_homework.eval80.common import digest, read, write

from .dependencies import graph, s, search_space
from .grammar import grammar, menu_grammar
from .skills import BELL, DUAL, HAND, card, compile_plan, ensure, normalize, parse

MODES = {
    "V9-no-vision": "NoVision",
    "V9": "V9",
    "Direct-no-vision": "DirectBlind",
    "Direct": "Direct",
}
VISUAL = {"V9", "Direct"}


def compact(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)


def splice(task, old, obj):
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
    ensure(new != old, "No change")
    verify_ast(task, old, new, s.edits(old, new))
    return new


def verify_ast(task, old, new, edits):
    ensure(s.apply(old, edits) == new, "Patch replay mismatch")

    def statements(seq):
        return [ast.dump(x) for x in ast.parse(compile_plan(task, seq)).body[0].body] if seq else []

    patch_ast = [dict(p, insert=statements(p["insert"])) for p in edits]
    ensure(s.apply(statements(old), patch_ast) == statements(new), "AST patch mismatch")


def context(task, seq, d, visual):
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
        else:
            log = b.feedback(rec)
    log["prior"] = failures
    if old:
        g = graph(task, old)
        log.update(issues=g["flaws"], risks=g["risks"], links=g["links"])
    write(d / "feedback.json", log)
    return history, log, images


def prompt(task, history, log, menu, images):
    pre = card(task)
    if not history:
        side = b.v2_model.circle_side(images[0]) if task == BELL else None
        return (
            pre
            + "\nInitial head and left wrist RGB. "
            + (f"Circle hint {side}. " if side else "")
            + 'Return JSON only {"steps":["skill ARM ...", "..."],"reason":"brief"} with a complete program.'
        )
    old = history[-1]
    state = dict(
        previous=history[:-1],
        current=dict(enumerate(old)),
        evidence=log,
        remaining=3 - len(history),
    )
    intro = "\nAll prior attempts failed. moves=[index,return]; true does not prove success. Links=[producer,consumer,fact]. Keep working actions. "
    if menu:
        # Compact patches instead of duplicating the unchanged prefix six times.
        state["choices"] = [
            [
                i,
                r["score"],
                r["change"],
                r["why"],
                [[p["start"], p["delete"], p["insert"]] for p in r["patch"]],
            ]
            for i, r in enumerate(menu)
        ]
        rule = "Options=[id,score,change,why,edits]. Edits=[index,count,insert]. Select one. Return JSON only with integer id and exact why and change codes from that option."
    elif old:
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
    if len(text) > 6000 and menu:
        text = pre.split("\n")[0] + intro + rule + "\n" + compact(state)
    if len(text) > 6000:
        state.pop("previous", None)
        state["current"] = old
        text = (pre.split("\n")[0] if menu else pre) + intro + rule + "\n" + compact(state)
    if len(text) > 6000 and menu:
        # Factor repeated literals out of long multi-arm patches without dropping options.
        vocab = list(dict.fromkeys(old + [k for row in menu for k in row["steps"]]))
        state["current"] = [vocab.index(k) for k in old]
        state["vocabulary"] = vocab
        state["choices"] = [
            [i, r["score"], r["change"], r["why"], [vocab.index(k) for k in r["steps"]]]
            for i, r in enumerate(menu)
        ]
        text = (
            pre.split("\n")[0]
            + intro
            + "Program lists use zero-based vocabulary indices. "
            + rule.replace("edits]. Edits=[index,count,insert].", "program].")
            + "\n"
            + compact(state)
        )
    ensure(len(text) <= 6000, "Prompt exceeds budget")
    return text


def generate(task, seed, d, mode, k, seq, images):
    history, log, refs = context(task, seq, d, mode in VISUAL)
    if not seq:
        refs = images
    old = history[-1] if history else []
    menu = []
    if old and mode.startswith("V9"):
        begin = time.monotonic()
        with search_space(task, old):
            result = s.search(task, history, log)
            menu = v.menu_for(task, old, result, log)
        write(d / "search_time.json", time.monotonic() - begin)
        write(d / "search.json", result)
        write(d / "menu.json", menu)
    text = prompt(task, history, log, menu, refs)

    def call(*args, **kwargs):
        rule = menu_grammar(menu) if menu else grammar(task, old)
        write(d / "format.gbnf", rule)
        kwargs.pop("response_format", None)
        return official(
            *args,
            **kwargs,
            temperature=v.TEMP,
            seed=seed * 10 + k,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "grammar": rule},
        )

    start = time.monotonic()
    try:
        with e.once(d), patch.object(agent, "official_call", call):
            obj = b.v2_model.ask(d, "model", text, refs)
    finally:
        write(d / "cost.json", dict(images=len(refs), seconds=time.monotonic() - start))
    try:
        if menu:
            with search_space(task, old):
                steps = s.select(task, old, menu, obj)
                ensure(
                    obj["why"] == s.rationale(task, old, steps, log), "Reason does not match change"
                )
            edits = menu[obj["id"]]["patch"]
            why = obj["why"]
        elif old:
            steps = splice(task, old, obj)
            edits = s.edits(old, steps)
            why = obj["reason"]
        else:
            steps = normalize(task, obj.get("steps"))
            edits = s.edits([], steps)
            why = obj.get("reason", "")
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
            dict(
                id=obj.get("id"),
                reason=why,
                patch=edits,
                after=g,
                prior_hash=digest(old),
                actual_hash=digest(steps),
                kind="search" if menu else "edit" if old else "generation",
            ),
        )
        write(d / "steps.json", steps)
        write(d / "policy.py", code)
        return steps, code
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        write(
            d / "rejected.json",
            dict(
                error=str(exc)[:100] if isinstance(exc, ValueError) else "Invalid response format"
            ),
        )
        raise
