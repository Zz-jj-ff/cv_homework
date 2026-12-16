"""Offline summaries. One independent unit per task/seed; never resample attempts."""

import csv
import io
import math
from collections import Counter
from html import escape

import numpy as np

from .common import read, sequence, sha, write

COST = [
    "calls",
    "sent",
    "returned",
    "images",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "model_s",
    "sim_s",
    "search_s",
]
PAIRS = [("V9", m) for m in ["B1", "B2", "B3", "Resample", "V8", "V9-no-vision"]] + [
    ("V9-no-vision", "B2"),
    ("V8", "B2"),
    ("B3", "B2"),
]
FIELDS = ["first", "success", "recovery", "repairs", "attempts"]


def totals(seq):
    return {
        k: sum(x[k] for x in seq) if all(x.get(k) is not None for x in seq) else None for k in COST
    }


def instance(task, seed, mode, seq):
    first = int(seq[0]["success"])
    success = int(seq[-1]["success"])
    return dict(
        task=task,
        seed=seed,
        method=mode,
        first=first,
        success=success,
        recovery=success if not first else None,
        repairs=len(seq) - 1 if success else None,
        attempts=len(seq),
        status=seq[-1]["status"],
        **totals(seq),
    )


def wilson(x, n):
    if not n:
        return None, None
    z = 1.95996398454
    p = x / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (c - h) / (1 + z * z / n)), min(1.0, (c + h) / (1 + z * z / n))


def estimate(groups, rate=False, macro=False):
    a = [np.array(g, float) for g in groups if g]
    n = sum(map(len, a))
    if not n:
        return None, None, None
    if rate and not macro:
        x = sum(map(sum, a))
        return x / n, *wilson(x, n)
    rng = np.random.default_rng(908)
    w = None if macro else list(map(len, a))
    point = np.average([v.mean() for v in a], weights=w)
    samples = [rng.choice(v, (3000, len(v))).mean(axis=1) for v in a]
    lo, hi = np.quantile(np.average(samples, axis=0, weights=w), [0.025, 0.975])
    return float(point), float(lo), float(hi)


def metrics(scope, mode, rows):
    tasks = sorted(set(x["task"] for x in rows))
    r = dict(
        scope=scope,
        method=mode,
        n=len(rows),
        tasks=len(tasks),
        first_failed=sum(1 - x["first"] for x in rows),
        successes=sum(x["success"] for x in rows),
        recovered=sum(x["recovery"] or 0 for x in rows),
    )
    for k in FIELDS:
        groups = [[x[k] for x in rows if x["task"] == t and x[k] is not None] for t in tasks]
        r[k + "_n"] = sum(map(len, groups))
        r[k + "_tasks"] = sum(map(bool, groups))
        r[k], r[k + "_lo"], r[k + "_hi"] = estimate(groups, k in FIELDS[:3], scope == "macro")
    for s in ("", "_lo", "_hi"):
        r["generalization" + s] = r["success" + s]
    r.update(totals(rows))
    return r


def exact(w, losses):
    n = w + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, losses) + 1)) / 2**n)


def paired(scope, rows):
    result = []
    for a, b in PAIRS:
        idx = {(x["task"], x["seed"], x["method"]): x for x in rows}
        changes = []
        for (t, s, m), x in idx.items():
            y = idx.get((t, s, b))
            if m != a or not y:
                continue
            if x["first"] != y["first"]:
                raise ValueError("Mismatched initial")
            changes.append((t, x["first"], x["success"] - y["success"]))
        if not changes:
            continue
        w = sum(d > 0 for _, _, d in changes)
        losses = sum(d < 0 for _, _, d in changes)
        r = dict(
            scope=scope,
            A=a,
            B=b,
            n=len(changes),
            wins=w,
            losses=losses,
            ties=len(changes) - w - losses,
            p=exact(w, losses),
        )
        for k, subset in [("delta", changes), ("recovery_delta", [x for x in changes if not x[1]])]:
            r[k + "_n"] = len(subset)
            r[k], r[k + "_lo"], r[k + "_hi"] = estimate(
                [
                    [d for t, _, d in subset if t == task]
                    for task in sorted(set(t for t, _, _ in subset))
                ]
            )
        result.append(r)
    highest = 0
    for i, r in enumerate(sorted(result, key=lambda x: x["p"])):
        highest = max(highest, min(1.0, r["p"] * (len(PAIRS) - i)))
        r["holm"] = highest
    return result


def csvfile(path, rows, default):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else default)
    writer.writeheader()
    writer.writerows(rows)
    write(path, buf.getvalue())


STYLE = """<!doctype html><meta charset=utf-8><style>
body{font:15px/1.6 system-ui;margin:3vw;color:#173652;background:#f6f8fa}
table{white-space:nowrap;border-collapse:collapse;background:white}td,th{padding:6px;border:1px solid #ccd9e0}
th{background:#134862;color:white}details,pre{background:white;padding:10px;white-space:pre-wrap;overflow-wrap:anywhere}
img{width:30%;max-width:440px}summary{cursor:pointer;color:#126380}a{color:#096591}
</style>"""


def trajectory(case, folders):
    out = case / "trajectory.html"
    if out.exists() and all(
        (case / f / "result.json").stat().st_mtime_ns < out.stat().st_mtime_ns for f in folders
    ):
        return
    doc = [STYLE, '<a href="../index.html">返回总表</a><h1>' + case.name + "</h1>"]

    def frames(mapping):
        for cam, file in mapping.items():
            doc.append(
                f'<a href="{escape(folder + "/" + file)}"><img loading="lazy" title="{escape(cam)}" src="{escape(folder + "/" + file)}"></a>'
            )

    for folder, x in folders.items():
        d = case / folder
        doc.append(f'<h2 id="{folder}">{folder} · {escape(x["status"])}</h2>')
        for file in (
            "feedback.json",
            "scan.json",
            "model_response.txt",
            "verified.json",
            "change.diff",
            "policy.py",
            "menu.json",
            "model_input.json",
            "execution.json",
        ):
            p = d / file
            if p.exists():
                doc.append(
                    f"<details><summary>{file}</summary><pre>{escape(p.read_text())}</pre></details>"
                )
        if not (d / "execution.json").exists():
            continue
        rec = read(d / "execution.json")
        frames(rec["initial_frames"])
        for e in rec["events"]:
            doc.append(
                f"<h3>#{e['index']} {escape(e['action'])} → {e.get('move_returned')}</h3>执行前<br>"
            )
            frames(e["before"])
            doc.append("<br>执行后<br>")
            frames(e["after"])
        doc.append("<h3>最终帧</h3>")
        frames(rec["final_frames"])
    write(out, "\n".join(doc))


def contrast(case, task, seed):
    a, b = case / "V9_2", case / "NoVision_2"
    if not all((d / "result.json").exists() for d in (a, b)):
        return

    def menu(d):
        return [x["steps"] for x in read(d / "menu.json")] if (d / "menu.json").exists() else None

    x, y = menu(a), menu(b)
    r, s = read(a / "result.json"), read(b / "result.json")
    return dict(
        task=task,
        seed=seed,
        vision_images=r["images"],
        blind_images=s["images"],
        menu_changed=x != y if x is not None and y is not None else None,
        selection_changed=r["steps"] != s["steps"] if r["steps"] and s["steps"] else None,
        vision_success=r["success"],
        blind_success=s["success"],
    )


def report(root, light=False):
    cfg = read(root / "protocol.json")
    rows, attempts, visual = [], [], []
    observation_s = 0.0
    for task, seeds in cfg["seeds"].items():
        for seed in seeds:
            case = root / f"{task}_{seed}"
            if not case.exists():
                continue
            folders = {}
            for mode in cfg["modes"]:
                seq, done = sequence(case, mode)
                if done:
                    rows.append(instance(task, seed, mode, seq))
                for x in seq:
                    folders[x["folder"]] = x
            if light:
                continue
            obs = case / "observation/execution.json"
            if obs.exists():
                observation_s += read(obs)["elapsed_seconds"]
            if folders:
                trajectory(case, folders)
            attempts.extend(dict(task=task, seed=seed, **x) for x in folders.values())
            v = contrast(case, task, seed)
            if v:
                visual.append(v)
    csvfile(root / "instances.csv", rows, ["task", "seed", "method"])
    if light:
        return
    stats, pairs = [], []
    for scope in [*cfg["seeds"], "pooled", "macro"]:
        subset = [r for r in rows if r["task"] == scope or scope in ("pooled", "macro")]
        for m in cfg["modes"]:
            data = [r for r in subset if r["method"] == m]
            if data:
                stats.append(metrics(scope, m, data))
        if scope != "macro":
            pairs.extend(paired(scope, subset))
    for name, data, fields in [
        ("metrics", stats, ["scope", "method"]),
        ("pairs", pairs, ["scope", "A", "B"]),
        ("attempts", attempts, ["task", "seed", "folder"]),
        ("vision", visual, ["task", "seed"]),
    ]:
        csvfile(root / (name + ".csv"), data, fields)
    target = sum(map(len, cfg["seeds"].values())) * len(cfg["modes"])
    report_data = dict(
        protocol_sha256=sha(root / "protocol.json"),
        completed=len(rows),
        target=target,
        unique_submissions=len(attempts),
        physical_cost=totals(attempts),
        observation_s=observation_s,
        outcomes=dict(Counter(x["status"] for x in attempts)),
        metrics=stats,
        pairs=pairs,
        vision=visual,
        instances=rows,
    )
    write(root / "summary.json", report_data)
    render(root, report_data)


def render(root, data):
    md, html = [], [STYLE]

    def line(s):
        md.append(s + "\n")
        html.append("<p>" + escape(s) + "</p>")

    def table(headers, rows):
        md.extend(["|" + "|".join(headers) + "|", "|" + "---|" * len(headers)])
        html.append("<table><tr>" + "".join("<th>" + h + "</th>" for h in headers) + "</tr>")
        for row in rows:
            cells = [
                "N/A" if v is None else str(round(v, 5)) if isinstance(v, float) else str(v)
                for v in row
            ]
            md.append("|" + "|".join(cells) + "|")
            html.append("<tr>" + "".join("<td>" + escape(v) + "</td>" for v in cells) + "</tr>")
        html.append("</table>")
        md.append("")

    def ci(r, k):
        if r[k] is None:
            return "N/A"
        return f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"

    line(f"# Qwen4-35B-A3B · RoboTwin · 已完成 {data['completed']}/{data['target']} 组次")
    line("协议 SHA256 " + data["protocol_sha256"])
    line(
        "B1 只执行共享首轮，其他组最多三次且成功即停。仅汇总已完成组次，未跑完的子集可能偏向早成功。泛化限定为已知任务的新种子，等于 Success@K。"
    )
    line(
        "逐任务和合并比例用 Wilson 95% 区间。宏平均等权计入分母非零的任务。均值、宏平均和配对差使用按任务分层的场景 bootstrap 95% 区间（3000 次），小样本区间可能退化。"
    )
    table(
        [
            "范围",
            "方法",
            "n",
            "Success@1",
            "Success@K",
            "首败数",
            "恢复率",
            "成功数",
            "平均修复次数",
            "Attempts Used",
        ],
        [
            [
                r["scope"],
                r["method"],
                r["n"],
                ci(r, "first"),
                ci(r, "success"),
                r["first_failed"],
                ci(r, "recovery"),
                r["successes"],
                ci(r, "repairs"),
                ci(r, "attempts"),
            ]
            for r in data["metrics"]
        ],
    )
    line("## 推理与执行成本")
    line(
        f"去重后已入账提交 {data['unique_submissions']} 次，成本 {data['physical_cost']}。初始观测另耗时 {data['observation_s']:.2f}s。"
    )
    line(
        "下表为含共享首轮的组内总量。calls 为计费预算，sent 为已记录开始请求，returned 为完整响应。输入 token 含图像，服务未拆分时不估算视觉 token。缺失用 N/A 标示。"
    )
    table(
        ["范围", "方法", *COST],
        [
            [r["scope"], r["method"], *[r[k] for k in COST]]
            for r in data["metrics"]
            if r["scope"] != "macro"
        ],
    )
    line("## 配对比较与消融")
    line(
        "差值为 A 减 B。仅比较相同首轮的已完成交集，双侧精确 McNemar，按每个范围预设九组比较做 Holm 校正。共享首轮成功均为平局，去掉它们不改变检验。请只在冻结全集完成后解读显著性。"
    )
    table(
        ["范围", "A", "B", "n", "胜", "负", "成功率差", "首败数", "恢复率差", "p", "Holm"],
        [
            [
                r["scope"],
                r["A"],
                r["B"],
                r["n"],
                r["wins"],
                r["losses"],
                ci(r, "delta"),
                r["recovery_delta_n"],
                ci(r, "recovery_delta"),
                r["p"],
                r["holm"],
            ]
            for r in data["pairs"]
        ],
    )
    for k, title in [("menu_changed", "候选序列或顺序"), ("selection_changed", "实际提交程序")]:
        v = [x[k] for x in data["vision"] if x[k] is not None]
        line(
            f"V9 对无视觉版首次修复的{title}发生变化 {sum(v)}/{len(v)}（仅可比对，详见 vision.csv）。"
            if v
            else title + "暂无可比样本。"
        )
    line(
        "视觉消融关闭执行后图像反馈，保留初始观测。变化不能单独证明视觉诊断正确。缺少独立标签，不计算定位准确率或 F1。"
    )
    line("## 执行轨迹与失败分布")
    line("按物理提交统计 " + str(data["outcomes"]))
    line(
        "initial 是共享首次提交，Ours 表示 V8，NoVision 表示 V9 无视觉版。页面按动作显示三视角前后帧、上轮反馈、模型回复和实际代码差异。"
    )
    for title, cond in [
        ("恢复成功", lambda r: r["recovery"] == 1),
        ("修复失败", lambda r: not r["success"] and r["method"] != "B1"),
        ("首轮成功", lambda r: r["first"]),
    ]:
        line("### " + title)
        for r in data["instances"]:
            if not cond(r) or r["first"] and r["method"] != "B1":
                continue
            link = f"{r['task']}_{r['seed']}/trajectory.html"
            label = (
                f"{r['task']} · {r['seed']} · {r['method']} · {r['attempts']} 次 · {r['status']}"
            )
            md.append(f"- [{label}]({link})")
            html.append(f'<a href="{link}">{escape(label)}</a><br>')
    write(root / "report.md", "\n".join(md))
    write(root / "index.html", "\n".join(html))
