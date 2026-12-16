"""Parameterized skill factorial experiment using the frozen budget and supervisor."""

import json
import subprocess
import sys
from contextlib import ExitStack
from html import escape
from pathlib import Path
from unittest.mock import patch

from cv_homework.eval80 import cli
from cv_homework.eval80 import common as c
from cv_homework.eval80 import engine as e
from cv_homework.eval80 import report as rp

from . import repair, runtime
from . import skills as sk

HERE = Path(__file__).resolve().parent
LOCK = HERE / "frozen.json"
DEV = {sk.HAND: [803]}
TEST = c.SPLIT
BASE = c.OUT.parent
MODES = repair.MODES
PAIRS = [
    ("Direct", "Direct-no-vision"),
    ("V9", "V9-no-vision"),
    ("Direct", "V9"),
    ("Direct-no-vision", "V9-no-vision"),
]


def manifest():
    parent = c.verify()
    paths = [
        *HERE.glob("*.py"),
        HERE.parent / "run_param.sh",
        HERE.parent / "skill_program.py",
        c.ROOT / "envs/utils/action.py",
    ]
    src = {str(f.relative_to(c.ROOT)): c.sha(f) for f in paths if not f.name.startswith("test_")}
    return dict(
        parent_hash=c.sha(c.LOCK),
        sources={**parent["sources"], **src},
        cards={t: sk.card(t) for t in TEST},
        model=parent["model_alias"],
        temperature=parent["temperature"],
        ctx=parent["context"],
        K=c.K,
        samples=parent["sample_seed"],
        max_tokens=512,
        max_images_per_call=2,
        request_timeout=c.MODEL_TIMEOUT,
        reset=parent["reset"],
        smooth="v3_motion.smooth",
        max_steps=sk.LIMIT,
        methods=MODES,
        development=DEV,
        test=TEST,
        paired=PAIRS,
        search="V9 parameter grid, empty menu -> direct splice",
        direct="one model call; no scoring, ranking or search",
    )


def protocol(dev):
    frozen = c.read(LOCK)
    if frozen != json.loads(json.dumps(manifest())):
        raise RuntimeError("Protocol drift")
    return dict(
        frozen, seeds=DEV if dev else TEST, modes=list(MODES), split="dev" if dev else "test"
    )


def render(root, data):
    md = []
    html = [rp.STYLE, "<title>Parameterized Skill Repair</title>"]

    def line(t):
        md.append(t + "\n")
        html.append("<p>" + escape(t) + "</p>")

    def table(head, rows):
        md.extend(["|" + "|".join(head) + "|", "|" + len(head) * "---|"])
        html.append("<table><tr>" + "".join("<th>" + escape(x) + "</th>" for x in head) + "</tr>")
        for row in rows:
            cells = [
                "N/A" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x) for x in row
            ]
            md.append("|" + "|".join(cells) + "|")
            html.append("<tr>" + "".join("<td>" + escape(x) + "</td>" for x in cells) + "</tr>")
        md.append("")
        html.append("</table>")

    line(f"# Parameterized Skill Repair · {root.name} · {data['completed']}/{data['target']}")
    line(
        "四组共享首次程序。后缀 -no-vision 关闭执行后视觉，Direct 直接编辑，V9 在共享技能上离散搜索。仅统计已完成组次。开发结果不计正式泛化。"
    )
    line(
        "同任务新场景泛化率等于 Success@3。比例用 Wilson 95% 区间，宏平均和均值用分层 bootstrap。明细见 metrics.csv。"
    )

    def ci(x, k):
        return f"{x[k]:.3f} [{x[k + '_lo']:.3f}, {x[k + '_hi']:.3f}]" if x[k] != None else "N/A"

    table(
        [
            "范围",
            "方法",
            "n",
            "首轮",
            "Success@3",
            "首败",
            "恢复率",
            "成功数",
            "平均修复次数",
            "尝试次数",
            "调用",
            "图片",
            "token",
            "推理秒",
            "仿真秒",
            "搜索秒",
        ],
        [
            [
                x["scope"],
                x["method"],
                x["n"],
                ci(x, "first"),
                ci(x, "success"),
                x["first_failed"],
                ci(x, "recovery"),
                x["successes"],
                x["repairs"],
                x["attempts"],
                *[
                    x[k]
                    for k in ("calls", "images", "total_tokens", "model_s", "sim_s", "search_s")
                ],
            ]
            for x in data["metrics"]
        ],
    )
    line(
        "各组含共享首轮。已入账去重成本 "
        + str(data["physical_cost"])
        + "。初始观测另耗时 %.2f 秒。" % data["observation_s"]
    )
    line("按相同场景配对，差值为 A 减 B。双侧精确 McNemar，每个范围四组比较做 Holm 校正。")
    table(
        ["范围", "A", "B", "n", "胜", "负", "成功率差", "恢复率差", "p", "Holm"],
        [
            [
                r["scope"],
                r["A"],
                r["B"],
                r["n"],
                r["wins"],
                r["losses"],
                ci(r, "delta"),
                ci(r, "recovery_delta"),
                r["p"],
                r["holm"],
            ]
            for r in data["pairs"]
        ],
    )
    line(
        "同一程序下的视觉消融和第一次实际编辑见 first_edits.csv。各轮参数、空菜单回退和拒绝原因见 patches.csv。"
    )
    records = []
    edits = []
    for task, seeds in c.read(root / "protocol.json")["seeds"].items():
        for seed in seeds:
            case = root / f"{task}_{seed}"
            if not (case / "trajectory.html").exists():
                continue
            link = case.name + "/trajectory.html"
            md.append(f"- [{case.name}]({link})")
            html.append(f'<a href="{link}">{case.name}</a><br>')
            for m in MODES:
                seq, _ = c.sequence(case, m)
                for i, r in enumerate(seq[1:], 2):
                    d = case / r["folder"]

                    def load(name, default=None):
                        return c.read(d / name) if (d / name).exists() else default

                    info = load("verified.json", {})
                    p = load("menu.json")
                    records.append(
                        dict(
                            task=task,
                            seed=seed,
                            method=m,
                            k=i,
                            status=r["status"],
                            kind=info.get("kind"),
                            menu_size=None if p is None else len(p),
                            reason=info.get("reason"),
                            patch=info.get("patch"),
                            error=load("rejected.json"),
                            steps=r["steps"],
                        )
                    )
            for a, b in PAIRS[:2]:
                x, y = [c.sequence(case, m)[0] for m in (a, b)]
                if min(len(x), len(y)) > 1:
                    edits.append(
                        dict(
                            task=task,
                            seed=seed,
                            visible=a,
                            blind=b,
                            changed=x[1]["steps"] != y[1]["steps"],
                            visible_result=x[1]["status"],
                            blind_result=y[1]["status"],
                        )
                    )
    rp.csvfile(root / "patches.csv", records, ["task", "seed", "method"])
    rp.csvfile(root / "first_edits.csv", edits, ["task", "seed", "visible"])
    c.write(root / "index.html", "\n".join(html))
    c.write(root / "report.md", "\n".join(md))


def bind(ctx, root, cfg):
    def verify():
        if (root / "protocol.json").exists() and c.read(root / "protocol.json") != cfg:
            raise RuntimeError("Run mismatch")
        return cfg

    for mod in (c, e, cli):
        for key, value in dict(OUT=root, MODES=MODES, SPLIT=cfg["seeds"]).items():
            ctx.enter_context(patch.object(mod, key, value))
    for mod, key, value in [
        (cli, "verify", verify),
        (cli, "LOCK", LOCK),
        (cli, "TASKS", list(cfg["seeds"])),
        (e, "verify", verify),
        (e, "compile_plan", sk.compile_plan),
        (e, "generate", repair.generate),
        (e, "execute", runtime.execute),
        (rp, "PAIRS", PAIRS),
        (rp, "render", render),
    ]:
        ctx.enter_context(patch.object(mod, key, value))
    return verify()


def main():
    dev = "--dev" in sys.argv
    if dev:
        sys.argv.remove("--dev")
    if sys.argv[1:] == ["freeze"]:
        if LOCK.exists():
            raise RuntimeError("Already frozen")
        c.write(LOCK, manifest())
        return
    root = BASE / ("param_dev" if dev else "param_test80")
    cfg = protocol(dev)
    with ExitStack() as ctx:
        bind(ctx, root, cfg)
        if sys.argv[1:2] == ["worker"]:
            return e.run(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
        popen = subprocess.Popen

        def launch(args, *a, **kw):
            if "cv_homework.eval80.engine" in args:
                i = args.index("cv_homework.eval80.engine")
                args = [
                    *args[:i],
                    "cv_homework.param.run",
                    *(["--dev"] if dev else []),
                    "worker",
                    *args[i + 1 :],
                ]
            return popen(args, *a, **kw)

        with patch.object(subprocess, "Popen", launch):
            cli.main()


if __name__ == "__main__":
    main()
