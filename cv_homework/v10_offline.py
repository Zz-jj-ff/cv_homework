"""Evaluation-only replay, never imported by the ranking or worker code."""

from statistics import mean

from .eval80.common import OUT, read, v9, write
from .eval80.report import csvfile
from .v10_credit import BASE, METHODS, attributes, blind, rank, s


def diversity(task, old, rows):
    specs = s.schemas(task)[0]
    attrs = [attributes(old, r, specs) for r in rows[:6]]
    return dict(
        classes=len(set().union(*(a[1] for a in attrs))),
        sites=len(set().union(*(a[0] for a in attrs))),
        kinds=len(set(r["kind"] for r in rows[:6])),
    )


def replay(task, case, trials):
    records = []
    seen = set()
    for method, seq in trials.items():
        for i, t in enumerate(seq[1:], 1):
            hist = [x["steps"] for x in seq[:i]]
            key = str(hist)
            d = case / t["folder"]
            if key in seen or not hist[-1] or not (d / "search.json").exists():
                continue
            # Use a recorded visual state only. Deduplicate identical histories across branches.
            if "NoVision" in d.name or d.name.startswith("NoVision"):
                continue
            seen.add(key)
            log = read(d / "feedback.json")
            scan = read(d / "scan.json") if (d / "scan.json").exists() else []
            base = BASE(task, hist, blind(log))
            good = {
                tuple(q[i]["steps"])
                for q in trials.values()
                if len(q) > i and q[i]["success"] and [x["steps"] for x in q[:i]] == hist
            }
            for m in METHODS:
                data = rank(task, hist, log, scan, m, base)
                rows = data["candidates"]
                keys = [tuple(x["steps"]) for x in rows]
                if m == "V9" and d.name == f"V9_{i + 1}":
                    assert keys == [
                        tuple(x["steps"]) for x in read(d / "search.json")["candidates"]
                    ]
                ranks = [keys.index(x) + 1 if x in keys else None for x in sorted(good)]
                records.append(
                    dict(
                        case=case.name,
                        source=d.name,
                        k=i + 1,
                        method=m,
                        weight=data.get("weight"),
                        pool=len(keys),
                        labels=len(good),
                        ranks=ranks,
                        hit=sum(bool(r and r <= 6) for r in ranks),
                        **diversity(task, hist[-1], rows),
                        targets=sorted(good),
                        menu=keys[:6],
                    )
                )
    return records


def save(root, rows):
    write(root / "replay.json", rows)
    csvfile(
        root / "ranking.csv",
        [{k: v for k, v in x.items() if k not in ("targets", "menu")} for x in rows],
        ["case"],
    )
    summary = {}
    for m in METHODS:
        sub = [x for x in rows if x["method"] == m]
        if not sub:
            continue
        summary[m] = dict(
            states=len(sub),
            hits=sum(x["hit"] for x in sub),
            known=sum(x["labels"] for x in sub),
            **{k: round(mean(x[k] for x in sub), 3) for k in ("classes", "sites", "kinds")},
        )
    write(root / "ranking_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    rows = []
    for p in sorted(v9.ROOT.glob("*/trials.json")):
        task = p.parent.name.rsplit("_", 1)[0]
        trials = read(p)
        rows += replay(task, p.parent, {"V9": trials["V9"], **trials})
    save(OUT.parent / "v10_offline", rows)
