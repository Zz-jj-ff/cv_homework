"""Only ranking and shortlist selection. Never read outcomes, paths or scene IDs here."""

from . import v9_search as s

BASE = s.search
METHODS = {
    "V9-no-vision": "NoVision",
    "V9": "V9",
    "Code+Diversity": "NoVision_Diversity",
    "V10-Credit": "V9_Credit",
    "V10-Confidence": "V9_Confidence",
    "V10-Full": "V9_Full",
}


def blind(log):
    return {
        k: v for k, v in log.items() if k in ("moves", "exception", "success", "statement", "error")
    }


def confidence(log, scan):
    # Existing visual features only. Lack of motion or a sparse wrist track alone is ambiguous.
    if not log.get("alarm"):
        return 0.0
    row = next((r for r in scan if r["index"] == log.get("head_RGB_before_after_step")), None)
    if not row:
        return 0.0
    features = row.get("features", {})
    motion = features.get("motion") or {}
    cues = row["components"]
    supported = []
    for key, value in cues.items():
        if value <= 0:
            continue
        if key in ("drop", "tilt") and all(features.get("red_extent") or [None]):
            supported.append(value)
        if key == "no_rise" and "green_rise" in features:
            supported.append(value)
        if key == "drift" and (
            motion.get("red")
            or motion.get("green")
            or motion.get("tracked", 0) >= 5
            and motion.get("left_wrist_dy") is not None
        ):
            supported.append(value)
        if key == "right_drift" and features.get("right_dy") is not None:
            supported.append(value)
    return min(1.0, max(supported, default=0.0)) if max(supported, default=0.0) >= 0.5 else 0.0


def propagate(graph, at):
    # Maximum product along backwards paths on the acyclic producer-consumer graph.
    credit = {at: 1.0}
    edges = [
        (a, b, 0.45 if key.startswith("order:") else 0.8) for a, b, key in graph["links"] if a >= 0
    ]
    edges.extend((src, i, 0.65) for i, _, _, src in graph["risks"] if src >= 0)
    for i in range(at, -1, -1):
        if i not in credit:
            continue
        for src, dst, weight in edges:
            if dst == i and src < i:
                credit[src] = max(credit.get(src, 0), credit[i] * weight)
    return credit


def attributes(old, row, spec):
    sites = set()
    classes = set()
    for part in row["patch"]:
        i, n = part["start"], part["delete"]
        sites.update(range(i, i + n))
        inserted = part["insert"]
        for name in inserted or old[i : i + n]:
            op = spec[name]
            classes.add((row["kind"], op["verb"], op["arm"]))
            if not n:
                # Attribute an insertion to the preceding producer on the affected arm.
                prior = next(
                    (j for j in range(i - 1, -1, -1) if spec[old[j]]["arm"] == op["arm"]), None
                )
                if prior is not None:
                    sites.add(prior)
                elif i < len(old):
                    sites.add(i)
    return sites, classes


def shortlist(rows):
    if not rows:
        return []
    chosen = []

    def take(options, reason):
        r = next((r for r in options if r not in chosen), None)
        if r is not None:
            r["seat"] = reason
            chosen.append(r)

    base = sorted(rows, key=lambda r: r["base_rank"])
    for r in base[:2]:
        take([r], "base")
    for group in ("local", "upstream"):
        if not any(r["region"] == group for r in chosen):
            take((r for r in rows if r["region"] == group), "reserve_" + group)
    while len(chosen) < min(len(rows), s.MENU):
        used = {c for r in chosen for c in r["classes"]}
        sites = {i for r in chosen for i in r["sites"]}

        def utility(r):
            return (
                r["score"]
                + 0.65 * bool(set(r["classes"]) - used)
                + 0.3 * bool(set(r["sites"]) - sites)
            )

        take(sorted((r for r in rows if r not in chosen), key=utility, reverse=True), "diversity")
    # Preserve the score order of retained candidates, including deterministic ties.
    return [r for r in rows if r in chosen] + [r for r in rows if r not in chosen]


def rank(task, history, log, scan, method, base=None):
    import copy

    if method == "V9":
        return BASE(task, history, log)
    data = copy.deepcopy(base) if base is not None else BASE(task, history, blind(log))
    if method == "V9-no-vision":
        return data
    if method not in METHODS:
        raise ValueError(method)
    old = history[-1]
    spec, _ = s.schemas(task)
    at = log.get("head_RGB_before_after_step") if log.get("alarm") else None
    if type(at) != int or not 0 <= at < len(old):
        at = None
    weight = 0.0
    if at is not None and method != "Code+Diversity":
        weight = 1.0 if method == "V10-Credit" else confidence(log, scan)
    credit = propagate(data["graph"], at) if weight else {}
    rows = data["candidates"]
    for i, r in enumerate(rows, 1):
        sites, classes = attributes(old, r, spec)
        best = max((credit.get(j, 0.0) for j in sites), default=0.0)
        region = ("local" if at in sites else "upstream") if best else "other"
        bonus = round(1.1 * weight * best, 4)
        r.update(
            base_rank=i,
            base_score=r["score"],
            sites=sorted(sites),
            region=region,
            classes=sorted(":".join(c) for c in classes),
            score=round(r["score"] + bonus, 4),
        )
        r["terms"]["visual"] = bonus
    rows.sort(key=lambda r: -r["score"])
    for i, r in enumerate(rows, 1):
        r["score_rank"] = i
    if method in ("Code+Diversity", "V10-Full"):
        data["candidates"] = shortlist(rows)
    data.update(
        observation=at if method != "Code+Diversity" else None,
        weight=weight,
        credit=credit,
        visual=at if weight else None,
    )
    return data
