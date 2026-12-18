"""Recompute Final7 outcomes and paired tests offline using the standard library."""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/final7"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(name, keys):
    items = read_csv(name)
    result = {tuple(row[k] for k in keys): row for row in items}
    require(len(items) == len(result), f"Duplicate row in {name}")
    return result


def exact(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def main():
    raw = (DATA / "protocol.json").read_bytes()
    cfg = json.loads(raw)
    summary = json.loads((DATA / "summary.json").read_text())
    require(
        hashlib.sha256(raw).hexdigest() == summary["protocol_sha256"], "Protocol hash"
    )
    original = json.loads((DATA.parent / "manifests/final7.json").read_text())
    require(cfg["sources"] == original["sources"], "Archived source hashes")
    current = json.loads((ROOT / "cv_homework/final7/frozen.json").read_text())
    for field, value in original.items():
        if field != "sources":
            require(current[field] == value, field)
    for path, digest in current["sources"].items():
        if path != "cv_homework/run_final7.sh":
            require(digest == cfg["sources"][path], path)
        if path.startswith(("cv_homework/", "dagger_takeover/")):
            source = ROOT / path
            if path == "dagger_takeover/local_qwen3_vl_server.py":
                source = ROOT / "repro/legacy" / source.name
            require(hashlib.sha256(source.read_bytes()).hexdigest() == digest, path)

    modes = cfg["modes"]
    cases = [(t, str(s)) for t, seeds in cfg["seeds"].items() for s in seeds]
    rows = index("instances.csv", ("task", "seed", "method"))
    attempts = index("attempts.csv", ("task", "seed", "folder"))
    require(len(cases) == 80 and len(modes) == 7 and cfg["K"] == 3, "Design")
    require(len(rows) == summary["completed"] == summary["target"] == 560, "Coverage")
    used = set()
    result = {}
    for case in cases:
        for m in modes:
            row = rows[case + (m,)]
            outcomes = []
            for k in range(1, 2 if m == "B1" else 4):
                key = case + ("initial" if k == 1 else f"{m}_{k}",)
                used.add(key)
                attempt = attempts[key]
                if k > 1 and m in ("B2", "P3Blind"):
                    require(int(attempt["images"]) == 0, key)
                outcomes.append(int(attempt["status"] == "success"))
                if outcomes[-1]:
                    break
            require(
                [int(row[x]) for x in ("attempts", "first", "success")]
                == [len(outcomes), outcomes[0], outcomes[-1]],
                (case, m),
            )
            result[case, m] = outcomes[-1]
    require(
        used == set(attempts) and len(used) == summary["unique_submissions"],
        "Attempt ledger",
    )
    for field in ("calls", "sent", "returned", "images", "total_tokens"):
        require(
            sum(int(a[field]) for a in attempts.values())
            == summary["physical_cost"][field],
            field,
        )

    metrics = index("metrics.csv", ("scope", "method"))
    pairs = index("pairs.csv", ("scope", "A", "B"))
    for scope in [*cfg["seeds"], "pooled"]:
        selected = [case for case in cases if scope in (case[0], "pooled")]
        first = sum(result[c, "B1"] for c in selected)
        tests = []
        for m in modes:
            successes = sum(result[c, m] for c in selected)
            totals = [
                len(selected),
                successes,
                len(selected) - first,
                successes - first,
            ]
            require(
                totals
                == [
                    int(metrics[scope, m][k])
                    for k in ("n", "successes", "first_failed", "recovered")
                ],
                (scope, m),
            )
            if scope == "pooled":
                print(
                    f"{m:10} {successes}/80   recovered {successes - first}/{80 - first}"
                )
            if m == "P3":
                continue
            delta = [result[c, "P3"] - result[c, m] for c in selected]
            w, l = delta.count(1), delta.count(-1)
            row = pairs[scope, "P3", m]
            require(
                [w, l, delta.count(0)]
                == [int(row[k]) for k in ("wins", "losses", "ties")],
                m,
            )
            tests.append((exact(w, l), m))
        holm = 0
        for i, (p, m) in enumerate(sorted(tests)):
            holm = max(holm, min(1, p * (len(tests) - i)))
            row = pairs[scope, "P3", m]
            require(
                math.isclose(p, float(row["p"]))
                and math.isclose(holm, float(row["holm"])),
                (scope, m),
            )
    print(
        f"Verified {len(rows)} groups, {len(used)} unique submissions and {len(pairs)} paired tests."
    )


if __name__ == "__main__":
    main()
