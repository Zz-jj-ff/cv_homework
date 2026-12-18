"""Stratify by first submission, using only completed paired instances."""

import itertools
from collections import defaultdict

from cv_homework.aware.skills import BASE, parse
from cv_homework.eval80 import common as c
from cv_homework.eval80 import report as rp


def breakdown(root, data, table, line):
    groups = defaultdict(list)
    edits = []
    for row in data["instances"]:
        task, seed, m = row["task"], row["seed"], row["method"]
        case = root / f"{task}_{seed}"
        seq, _ = c.sequence(case, m)
        status = seq[0]["status"]
        if not row["first"]:
            for scope in (task, "pooled"):
                groups[scope, m, status].append(row["success"])
        for prev, cur in itertools.pairwise(seq):
            old, new = prev["steps"], cur["steps"]
            if not old or not new:
                continue

            def sig(steps, task=task):
                return [[(o.name, o.obj, o.target, o.arm) for o in parse(task, x)] for x in steps]

            edits.append(
                {
                    "task": task,
                    "seed": seed,
                    "method": m,
                    "folder": cur["folder"],
                    "numeric_only": old != new and sig(old) == sig(new),
                    "new_skill": any(o.name in BASE for x in new for o in parse(task, x)),
                    "success": cur["success"],
                }
            )
    strata = []
    for (scope, m, status), out in sorted(groups.items()):
        lo, hi = rp.wilson(sum(out), len(out))
        strata.append(
            {
                "scope": scope,
                "method": m,
                "first_status": status,
                "n": len(out),
                "recovered": sum(out),
                "rate": sum(out) / len(out),
                "lo": lo,
                "hi": hi,
            }
        )
    rp.csvfile(root / "recovery_by_failure.csv", strata, ["scope", "method", "first_status"])
    rp.csvfile(root / "edit_types.csv", edits, ["task", "seed", "method"])
    line(
        "按首败分层。无分母的类别不展示。数值编辑与新技能使用见 edit_types.csv，统计相邻两轮均通过检查的修改。"
    )
    table(
        ["方法", "首败类型", "数量", "恢复", "恢复率"],
        [
            [r[k] for k in ("method", "first_status", "n", "recovered", "rate")]
            for r in strata
            if r["scope"] == "pooled"
        ],
    )
    comparisons = []
    by = {(r["task"], r["seed"], r["method"]): r["success"] for r in data["instances"]}
    for a, b in [("P3", m) for m in ("B1", "B2", "B3", "Resample", "P2", "P3Blind")]:
        paired = [
            (s, by[t, n, b])
            for (t, n, m), s in by.items()
            if m == a and t != "stack_blocks_two" and (t, n, b) in by
        ]
        prior = sum(y for x, y in paired)
        lost = sum(y and not x for x, y in paired)
        comparisons.append(
            {
                "method": a,
                "baseline": b,
                "n": len(paired),
                "prior_success": prior,
                "lost": lost,
                "gained": sum(x and not y for x, y in paired),
                "regression": lost / prior if prior else None,
            }
        )
    rp.csvfile(root / "transfer.csv", comparisons, ["method", "baseline"])
    table(
        ["非堆叠方法", "对照", "配对数", "原成功数", "退步数", "新增成功", "退步率"],
        [list(x.values()) for x in comparisons],
    )
    rates = []
    for m in c.read(root / "protocol.json")["modes"]:
        selected = [x for x in edits if x["method"] == m]
        numeric = [x for x in selected if x["numeric_only"]]
        used = [x for x in selected if x["new_skill"]]
        rates.append(
            {
                "method": m,
                "edits": len(selected),
                "with_object_skill": len(used),
                "numeric_only": len(numeric),
                "numeric_success": sum(x["success"] for x in numeric),
                "numeric_success_rate": sum(x["success"] for x in numeric) / len(numeric)
                if numeric
                else None,
            }
        )
    rp.csvfile(root / "edit_rates.csv", rates, ["method"])
    table(
        ["方法", "可比编辑", "含新技能", "仅改参数", "改参数后成功", "改参数后成功率"],
        [list(x.values()) for x in rates],
    )
