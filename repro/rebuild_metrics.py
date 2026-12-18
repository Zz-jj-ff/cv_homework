"""Regenerate the numerical Final7 tables in memory from the public attempt ledger."""

import math
import sys
from pathlib import Path
from unittest.mock import patch

from check_results import index, read_csv, require


def compare(records, name, keys):
    reference = index(name, keys)
    for row in records:
        key = tuple(str(row[k]) for k in keys)
        expected = reference.pop(key)
        require(row.keys() == expected.keys(), name)
        for field, x in row.items():
            y = expected[field]
            if x is None:
                ok = not y
            elif isinstance(x, str):
                ok = x == y
            else:
                ok = math.isclose(x, float(y), rel_tol=1e-12, abs_tol=1e-12)
            require(ok, (name, key, field, x, y))
    require(not reference, name)
    print(f"Matched {len(records)} rows of {name}.")


def main():
    sys.path.insert(0, str(Path.cwd()))
    from cv_homework.eval80 import report
    from cv_homework.final7.run import MODES, PAIRS

    cases = {}
    for row in read_csv("attempts.csv"):
        case = row["task"], int(row["seed"])
        row["success"] = row["status"] == "success"
        for field in report.COST:
            row[field] = float(row[field])
        cases.setdefault(case, {})[row["folder"]] = row
    rows = []
    for (task, seed), folders in cases.items():
        for mode in MODES:
            seq = [folders["initial"]]
            for k in (2, 3):
                if mode == "B1" or seq[-1]["success"]:
                    break
                seq.append(folders[f"{mode}_{k}"])
            rows.append(report.instance(task, seed, mode, seq))
    compare(rows, "instances.csv", ("task", "seed", "method"))
    metrics, pairs = [], []
    with patch.object(report, "PAIRS", PAIRS):
        for scope in sorted({t for t, _ in cases}) + ["pooled", "macro"]:
            group = [r for r in rows if scope in (r["task"], "pooled", "macro")]
            for m in MODES:
                metrics.append(report.metrics(scope, m, [r for r in group if r["method"] == m]))
            if scope != "macro":
                pairs.extend(report.paired(scope, group))
    compare(metrics, "metrics.csv", ("scope", "method"))
    compare(pairs, "pairs.csv", ("scope", "A", "B"))


if __name__ == "__main__":
    main()
