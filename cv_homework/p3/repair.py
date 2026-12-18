"""Frozen P2 baselines and cumulative P3 ablations. Only one model call per attempt."""

from contextlib import ExitStack
from unittest.mock import patch

from cv_homework.aware import effects, skills
from cv_homework.aware import guidance as gd
from cv_homework.aware import repair as parent
from cv_homework.eval80.common import write

from . import evidence, semantic

official = parent.official
MODES = {m: m for m in ("Contract", "Full", "Semantic", "Spatial", "P3")}
VISUAL = set(MODES)
original_augment = gd.augment
original_prompt = parent.prompt
original_ask = parent.b.v2_model.ask


def augment(task, seq, d, old, log, mode):
    records = original_augment(task, seq, d, "Full", old, log)
    if len(records) >= 2 and old == records[-1]["steps"]:
        delta = semantic.physical(task, records[-2]["steps"], old)
        edits = [
            [r["step"], r["binding"][1], r["delta_m"]["insertion"]]
            for r in delta
            if r["insertion_effect"]
        ]
        if edits:
            log["last_insertion_delta_m_step_arm_value"] = edits
    if mode in ("Spatial", "P3") and old:
        focus = log.get("motion_stop", log.get("head_RGB_before_after_step"))
        if focus is not None:
            edges = evidence.workspace(task, old, focus)
            if edges:
                log["workspace"] = {
                    "possible_interference": edges,
                    "confidence": "uncertain; no collision measurement",
                }
    if mode == "P3":
        evidence.refine(task, seq, d, old, log, records)
    return records


def prompt(task, history, log, extended, images):
    semantic_history = [[semantic.translate(s) for s in plan] for plan in history]
    info = dict(log)
    if "avoid" in info:
        info["avoid"] = [semantic.translate(s) for s in log["avoid"]]
    with patch.object(skills, "repair_card", semantic.card):
        for field in (
            "prior",
            "last_insertion_delta_m_step_arm_value",
            "arms",
            "upstream_hypotheses",
            "visual_contract",
            None,
        ):
            try:
                return original_prompt(task, semantic_history, info, extended, images)
            except ValueError as err:
                if str(err) != "Prompt exceeds budget" or field is None:
                    raise
                info.pop(field, None)


def generate(task, seed, d, mode, k, seq, images):
    enabled = bool(seq) and mode not in ("Contract", "Full")
    baseline = mode if mode in ("Contract", "Full") else "Full"
    current = []

    def add(t, items, dest, _mode, old, log):
        current.extend(old)
        return augment(t, items, dest, old, log, mode)

    def ask(*args, **kwargs):
        obj = original_ask(*args, **kwargs)
        if not isinstance(obj, dict):
            raise TypeError("Expected object")
        try:
            return semantic.decode(obj)
        except ValueError as err:
            write(d / "rejected.json", {"error": str(err)[:100]})
            raise

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(parent, "official", official))
        if enabled:
            ctx.enter_context(patch.object(gd, "augment", add))
            ctx.enter_context(patch.object(parent, "prompt", prompt))
            ctx.enter_context(patch.object(parent.b.v2_model, "ask", ask))
            if mode == "P3":
                ctx.enter_context(patch.object(effects, "review", evidence.checked))
                ctx.enter_context(patch.object(gd, "review", evidence.checked))
        steps, code = parent.generate(task, seed, d, baseline, k, seq, images)
    if enabled:
        displayed = [semantic.translate(line) for line in steps]
        restored = skills.normalize(
            task, [semantic.translate(line, native=True) for line in displayed]
        )
        if restored != steps:
            raise RuntimeError("Skill semantic round-trip mismatch")
        write(
            d / "physical.json",
            {"semantic_steps": displayed, "changes": semantic.physical(task, current, steps)},
        )
    return steps, code
