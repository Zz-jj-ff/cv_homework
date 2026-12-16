"""Post-execution evaluation. No model requests, candidate trials, or writes to V9."""

from collections import Counter
from contextlib import ExitStack
from html import escape

from .eval80 import report as rp
from .eval80.common import read, sequence, sha, stack, write
from .v10_credit import METHODS
from .v10_dev import LOCK, ROOT, SPLIT, bind, check
from .v10_offline import diversity, replay, save


def audit(case, t, task, seed):
    d = case / t["folder"]
    assert t["calls"] == t["sent"] == 1
    if not t["returned"]:
        assert not t["success"] and t["request"] == "request_failed"
    assert t["images"] <= 2
    if (d / "submitted.json").exists():
        sub = read(d / "submitted.json")
        assert sha(d / "policy.py") == sub["sha"] and sub["steps"] == t["steps"]
        assert read(d / "reset.json") == read(case / "observation/reset.json")
        rec = read(d / "execution.json")
        assert rec["seed"] == seed and rec["failure_category"] == t["status"]
        assert t["success"] == (t["status"] == "success")
        assert sub["sample_seed"] == seed * 10 + (1 if d.name == "initial" else int(d.name[-1]))
    if (d / "menu.json").exists():
        menu = read(d / "menu.json")
        assert len(menu) <= 6 and len(set(tuple(x["steps"]) for x in menu)) == len(menu)
        if menu and t["steps"]:
            approved = read(d / "verified.json")
            assert t["steps"] == menu[approved["id"]]["steps"] and not approved["after"]["flaws"]


def compare(rows):
    pairs = []
    for visible, control in [
        ("V9", "V9-no-vision"),
        ("V10-Credit", "V9-no-vision"),
        ("V10-Confidence", "V9-no-vision"),
        ("V10-Full", "Code+Diversity"),
        ("V10-Full", "V9-no-vision"),
        ("V10-Full", "V9"),
    ]:
        a, b = (
            {
                (x["task"], x["seed"]): x["recovery"]
                for x in rows
                if x["method"] == m and x["first"] == 0
            }
            for m in (visible, control)
        )
        common = a.keys() & b.keys()
        lost = sum(a[k] < b[k] for k in common)
        won = sum(a[k] > b[k] for k in common)
        old = sum(b[k] for k in common)
        pairs.append(
            dict(
                method=visible,
                reference=control,
                failed=len(common),
                wins=won,
                losses=lost,
                negative_rate=lost / len(common) if common else None,
                reference_recoveries=old,
                conditional_loss=lost / old if old else None,
                exact_p=rp.exact(won, lost) if common else None,
            )
        )
    return pairs


def main():
    check()
    rows, ranking, selected, unique = [], [], [], []
    observation = 0.0
    with ExitStack() as ctx:
        bind(ctx)
        ctx.enter_context(stack.bind())
        for task, seeds in SPLIT.items():
            for seed in seeds:
                case = ROOT / f"{task}_{seed}"
                if not case.exists():
                    continue
                trials, folders = {}, {}
                for m in METHODS:
                    seq, done = sequence(case, m)
                    if not done:
                        continue
                    assert 1 <= len(seq) <= 3 and not any(x["success"] for x in seq[:-1])
                    trials[m] = seq
                    rows.append(
                        dict(
                            rp.instance(task, seed, m, seq),
                            initial_status=seq[0]["status"],
                            physical_initial=(case / "initial/execution.json").exists(),
                            known_tokens=sum(t["total_tokens"] or 0 for t in seq),
                        )
                    )
                    for i, t in enumerate(seq):
                        folders[t["folder"]] = t
                        d = case / t["folder"]
                        if not i:
                            continue
                        if m in ("V9-no-vision", "Code+Diversity"):
                            assert t["images"] == 0
                        if not (d / "search.json").exists():
                            continue
                        search = read(d / "search.json")
                        menu = search["candidates"][:6]
                        key = next(
                            (j for j, x in enumerate(menu, 1) if x["steps"] == t["steps"]), None
                        )
                        selected.append(
                            dict(
                                case=case.name,
                                k=i + 1,
                                method=m,
                                history=[x["steps"] for x in seq[:i]],
                                weight=search.get("weight"),
                                observation=search.get("observation", search.get("visual")),
                                rank=key,
                                base_rank=menu[key - 1].get("base_rank") if key else None,
                                region=menu[key - 1].get("region") if key else None,
                                size=len(menu),
                                **diversity(task, seq[i - 1]["steps"], menu),
                                steps=t["steps"],
                                status=t["status"],
                            )
                        )
                if not folders:
                    continue
                observation += read(case / "observation/execution.json")["elapsed_seconds"]
                for t in folders.values():
                    audit(case, t, task, seed)
                    unique.append(dict(task=task, seed=seed, **t))
                rp.trajectory(case, folders)
                ranking += replay(task, case, trials)
    # Supplemental same-seed analysis. These programs never flow to the model or ranker.
    cross = []
    for x in selected:
        case = ROOT / x["case"]
        successes = {
            tuple(t["steps"])
            for t in unique
            if t["success"] and f"{t['task']}_{t['seed']}" == x["case"]
        }
        folder = case / (METHODS[x["method"]] + "_" + str(x["k"]))
        candidates = read(folder / "search.json")["candidates"]
        for goal in sorted(successes):
            if list(goal) in x["history"]:
                continue
            position = next(
                (i for i, r in enumerate(candidates, 1) if tuple(r["steps"]) == goal), None
            )
            cross.append(
                dict(
                    case=x["case"],
                    method=x["method"],
                    k=x["k"],
                    target=goal,
                    rank=position,
                    in_menu=bool(position and position <= 6),
                    chosen=x["steps"] == list(goal),
                    status=x["status"],
                    strict_label=any(
                        t["case"] == x["case"]
                        and t["steps"] == list(goal)
                        and t["status"] == "success"
                        and t["k"] == x["k"]
                        and t["history"] == x["history"]
                        for t in selected
                    ),
                )
            )
    rp.csvfile(ROOT / "same_scene.csv", cross, ["case", "method", "k"])
    save(ROOT, ranking)
    coverage = []
    for method in METHODS:
        sub = [x for x in selected if x["method"] == method]
        menus = [x for x in sub if x["size"]]
        pick = [x for x in menus if x["rank"] is not None]
        live = [x for x in ranking if x["method"] == method and x["menu"]]
        coverage.append(
            dict(
                method=method,
                searches=len(sub),
                empty=len(sub) - len(menus),
                selected=len(pick),
                not_selected=len(menus) - len(pick),
                success_selected=sum(x["status"] == "success" for x in pick),
                success_fallback=sum(not x["size"] and x["status"] == "success" for x in sub),
                first_choice=sum(x["rank"] == 1 for x in pick),
                visual_weight_positive=sum((x["weight"] or 0) > 0 for x in sub)
                if method.startswith("V10")
                else None,
                replay_nonempty=len(live),
                classes_when_nonempty=round(sum(x["classes"] for x in live) / len(live), 2)
                if live
                else None,
                sites_when_nonempty=round(sum(x["sites"] for x in live) / len(live), 2)
                if live
                else None,
            )
        )
    rp.csvfile(ROOT / "coverage.csv", coverage, ["method"])
    results = []
    for scope in ["all", *SPLIT]:
        for m in METHODS:
            group = [x for x in rows if x["method"] == m and scope in ("all", x["task"])]
            if group:
                results.append(rp.metrics(scope, m, group))
                results[-1]["known_tokens"] = sum(r["known_tokens"] for r in group)
    physical = [r for r in rows if r["physical_initial"]]
    pairs = compare(rows)
    clean_pairs = compare(physical)
    valid = [r for r in physical if r["sent"] == r["returned"] == r["calls"]]
    strict_pairs = compare(valid)
    valid_keys = Counter((r["task"], r["seed"]) for r in valid)
    shared = [r for r in valid if valid_keys[(r["task"], r["seed"])] == len(METHODS)]
    strict_results = [
        rp.metrics("all_six_without_service_failures", m, [r for r in shared if r["method"] == m])
        for m in METHODS
        if shared
    ]
    transfer = []
    for m, ref in [
        ("V9", "V9-no-vision"),
        ("V10-Credit", "V9-no-vision"),
        ("V10-Confidence", "V9-no-vision"),
        ("V10-Full", "Code+Diversity"),
    ]:
        a, b = ([r for r in ranking if r["method"] == k] for k in (m, ref))
        losses = wins = before = changed = first = 0
        for x, y in zip(a, b, strict=True):
            assert (x["case"], x["source"], x["targets"]) == (y["case"], y["source"], y["targets"])
            changed += x["menu"] != y["menu"]
            first += x["menu"][:1] != y["menu"][:1]
            for good in x["targets"]:
                before += good in y["menu"]
                losses += good in y["menu"] and good not in x["menu"]
                wins += good in x["menu"] and good not in y["menu"]
        transfer.append(
            dict(
                method=m,
                reference=ref,
                states=len(a),
                menu_changed=changed,
                top_changed=first,
                known_in_control=before,
                lost=losses,
                gained=wins,
                eviction_rate=losses / before if before else None,
            )
        )
    clean_results = [
        rp.metrics("executed_initial", m, [r for r in physical if r["method"] == m])
        for m in METHODS
        if any(r["method"] == m for r in physical)
    ]
    for name, table in [
        ("metrics", results),
        ("instances", rows),
        ("physical", unique),
        ("selection", selected),
        ("paired", pairs),
        ("paired_physical", clean_pairs),
        ("metrics_physical", clean_results),
        ("paired_valid", strict_pairs),
        ("metrics_shared_valid", strict_results),
        ("rank_transfer", transfer),
    ]:
        rp.csvfile(ROOT / (name + ".csv"), table, ["method"])
    costs = rp.totals(unique)
    complete = len(rows) == sum(map(len, SPLIT.values())) * len(METHODS)
    summary = read(ROOT / "ranking_summary.json")
    passed = False
    if complete and len(physical) == len(rows) and summary and summary["V10-Full"]["known"]:

        def recover(m, scope):
            return next(x["recovered"] for x in results if x["method"] == m and x["scope"] == scope)

        def full(scope):
            return recover("V10-Full", scope)

        passed = all(
            full("all") > recover(m, "all")
            and summary["V10-Full"]["hits"] >= summary[m]["hits"]
            and all(full(t) >= max(1, recover(m, t)) for t in SPLIT)
            for m in ("V9-no-vision", "V9")
        )
    write(
        ROOT / "summary.json",
        dict(
            protocol=sha(LOCK),
            complete=complete,
            advance=passed,
            physical=costs,
            coverage=coverage,
            observation_s=observation,
            status_counts=Counter(t["status"] for t in unique),
            metrics=results,
            paired=pairs,
            physical_initial_metrics=clean_results,
            physical_initial_pairs=clean_pairs,
            paired_valid=strict_pairs,
            shared_valid_metrics=strict_results,
            rank_transfer=transfer,
            known_tokens=sum(x["total_tokens"] or 0 for x in unique),
            ranking=summary,
        ),
    )
    lines = [
        "# V10 独立开发验证",
        f"完成 {len(rows)}/24 组次。"+("已达到正式评测门槛。" if passed else "未达到正式评测门槛。"),
        "",
        "|方法|Success@1|Success@3|恢复数/首败数|恢复率 Wilson 95%|已知 Recall@6|干预类别均值|调用|图像|已知 token|模型秒|仿真秒|搜索秒|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in results:
        if x["scope"] != "all":
            continue
        m = x["method"]
        a = summary.get(m, {})
        n = x["n"]
        ci = f"{x['recovery_lo']:.1%}–{x['recovery_hi']:.1%}" if x["first_failed"] else "N/A"
        recall = f"{a['hits']}/{a['known']}" if a.get("known") else "N/A"
        lines.append(
            f"|{m}|{round(x['first'] * n)}/{n}|{x['successes']}/{n}|{x['recovered']}/{x['first_failed']}|{ci}|{recall}|{a.get('classes', '—')}|{x['calls']}|{x['images']}|{x['known_tokens']}|{x['model_s']:.2f}|{x['sim_s']:.2f}|{x['search_s']:.2f}|"
        )
    lines += [
        "",
        f"每组含共享首轮。去重后计入 {costs['calls']} 次请求，完整返回 {costs['returned']} 次，记录输入图像 {costs['images']} 张，已知 {sum(x['total_tokens'] or 0 for x in unique)} token。模型 {costs['model_s']:.1f} 秒，仿真 {costs['sim_s']:.1f} 秒，搜索计时记录 {costs['search_s']:.1f} 秒，另有初始观测 {observation:.1f} 秒。原 V9 空菜单回退路径未记录搜索时长，因此搜索耗时为下界。",
        "",
        "## 视觉负迁移",
        "同一场景上对照恢复而本组未恢复，分母为配对首败数。括号内为以对照已恢复数作分母。前四对用于视觉比较，后两对为综合比较。",
        "",
    ]
    for x in pairs:
        lines.append(
            f"- {x['method']} 对 {x['reference']} 负迁移 {x['losses']}/{x['failed']}（{x['losses']}/{x['reference_recoveries']}），正迁移 {x['wins']}。分母为零时不定义。"
        )
    lines += [
        "",
        "## 仅首轮已执行的物理子集",
        "主表保留所有消耗预算的超时。701 首次请求在共享文件系统冷加载时超时，计入预算但未生成程序。后续预载相同权重。该场景没有共同的首轮可执行程序，以下单列其他场景的恢复情况。未知 token 不计入已知总量。详见 metrics_physical.csv 和 paired_physical.csv。",
        *[f"- {x['method']} 恢复 {x['recovered']}/{x['first_failed']}" for x in clean_results],
        "",
        "703 的 V9 第二轮发生请求连接错误，消耗一次预算。对比时再单列首轮已执行、两组都没有服务故障的交集（paired_valid.csv）。六组均无服务故障的共同子集见 metrics_shared_valid.csv。",
        *[
            f"- {x['method']} 对 {x['reference']} 净增 {x['wins'] - x['losses']}，负迁移 {x['losses']}/{x['failed']}"
            for x in strict_pairs
        ],
        "",
        "## 搜索和执行",
        "按实际分支计数，未生成菜单的整程序调用不算候选选择。最后两列来自去重回放中的非空菜单。",
        "|方法|搜索|空菜单|有菜单未选出|有效选择|选第一名|选择后成功|空菜单回退成功|非空类别均值|非空位置均值|",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[
            f"|{x['method']}|{x['searches']}|{x['empty']}|{x['not_selected']}|{x['selected']}|{x['first_choice']}|{x['success_selected']}|{x['success_fallback']}|{x['classes_when_nonempty']}|{x['sites_when_nonempty']}|"
            for x in coverage
        ],
        "",
        "## 同历史排序变化",
        "对照组菜单中的已知成功程序被排除的比例与真实恢复负迁移分开报告。0/0 表示无合格标签。",
        *[
            f"- {x['method']} 对 {x['reference']} 菜单变化 {x['menu_changed']}/{x['states']}，首位变化 {x['top_changed']}/{x['states']}，有效补丁移出 {x['lost']}/{x['known_in_control']}，新增 {x['gained']}"
            for x in transfer
        ],
        "",
        "同场景跨轮分析见 same_scene.csv。仅检查其他分支曾成功的完整程序在实际候选中的位置，不能据此推断未执行的补丁一定成功。严格同历史结果以上表为准。",
        "",
        "## 各场景首次成功轮次",
        "",
        "|任务与种子|" + "|".join(METHODS) + "|",
        "|---|" + "---|" * len(METHODS),
    ]
    for task, seeds in SPLIT.items():
        for seed in seeds:
            k = f"{task}_{seed}"
            values = {
                r["method"]: str(r["attempts"]) if r["success"] else "失败"
                for r in rows
                if r["seed"] == seed
            }
            if values:
                lines.append(
                    f"|[{k}]({k}/trajectory.html)|"
                    + "|".join(values.get(m, "—") for m in METHODS)
                    + "|"
                )
    lines += [
        "",
        "已知 Recall@6 只统计有视觉复盘记录的去重决策点上，同场景、同历史、同轮实际成功的唯一程序。未执行候选未知。干预类别按编辑类型、动作与手臂组合计数，一个程序可含多类。见 ranking.csv 和 replay.json。实际选择、排名、状态见 selection.csv。小样本仅供开发判断。",
    ]
    write(ROOT / "summary.md", "\n".join(lines) + "\n")
    page = [rp.STYLE, "<title>V10 · 视觉归因</title>"]
    table = False
    for line in lines:
        if line.startswith("|"):
            if line.startswith("|---"):
                continue
            if not table:
                page.append("<table>")
            tag = "td" if table else "th"
            table = True
            page.append("<tr>")
            for field in line.strip("|").split("|"):
                cell = escape(field)
                if field.startswith("[") and field.endswith("/trajectory.html)"):
                    label, url = field[1:-1].split("](")
                    cell = f'<a href="{escape(url)}">{escape(label)}</a>'
                page.append(f"<{tag}>{cell}</{tag}>")
            page.append("</tr>")
        else:
            if table:
                page.append("</table>")
            table = False
            tag = "h2" if line.startswith("#") else "p"
            page.append(f"<{tag}>{escape(line.lstrip('# '))}</{tag}>")
    page.append("<h2>运行记录</h2>")
    for name in [
        "summary.json",
        "ranking.csv",
        "same_scene.csv",
        "selection.csv",
        "paired.csv",
        "physical.csv",
        "replay.json",
        "protocol.json",
    ]:
        page.append(f'<a href="{name}">{name}</a> · ')
    write(ROOT / "index.html", "\n".join(page))


if __name__ == "__main__":
    main()
