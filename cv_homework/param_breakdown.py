"""Post-process completed groups without changing any policy, trace or score."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from cv_homework.eval80.common import read
from cv_homework.eval80.report import csvfile, wilson


def analyze(root):
    with (root / "instances.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        case = root / (row["task"] + "_" + row["seed"]) / "initial"
        if int(row["first"]):
            continue
        rec = read(case / "execution.json") if (case / "execution.json").exists() else {}
        first = read(case / "result.json")
        if rec.get("events"):
            category = "executed_failure"
        elif first["status"] == "invalid_candidate":
            category = "invalid_candidate"
        else:
            category = "other_no_action"
        for scope in [row["task"], "pooled"]:
            groups[scope, row["method"], category].append(int(row["success"]))
    table = []
    for (scope, method, category), values in sorted(groups.items()):
        n = len(values)
        k = sum(values)
        lo, hi = wilson(k, n)
        table.append(
            dict(
                scope=scope,
                method=method,
                initial_failure=category,
                n=n,
                recovered=k,
                rate=k / n,
                lo=lo,
                hi=hi,
            )
        )
    csvfile(
        root / "recovery_by_failure.csv",
        table,
        ["scope", "method", "initial_failure", "n", "recovered", "rate", "lo", "hi"],
    )
    for x in table:
        if x["scope"] == "pooled":
            print(x["method"], x["initial_failure"], str(x["recovered"]) + "/" + str(x["n"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    analyze(
        Path(__file__).resolve().parent / "outputs" / ("param_dev" if args.dev else "param_test80")
    )
