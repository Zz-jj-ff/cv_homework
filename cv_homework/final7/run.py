"""Final seven-way paired comparison with a shared first submission."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from html import escape
from pathlib import Path
from unittest.mock import patch

from cv_homework import sol_batch as sol
from cv_homework.aware import skills as sk
from cv_homework.eval80 import cli
from cv_homework.eval80 import common as c
from cv_homework.eval80 import engine as e
from cv_homework.eval80 import report as rp

from . import motion, repair

HERE = Path(__file__).resolve().parent
LOCK = HERE / "frozen.json"
TEST = {task: list(range(89001 + 20 * i, 89021 + 20 * i)) for i, task in enumerate(c.SPLIT)}
DEV = {task: list(range(88001 + 20 * i, 88005 + 20 * i)) for i, task in enumerate(TEST)}
BASE = c.OUT.parent
MODES = repair.MODES
PAIRS = [("P3", x) for x in MODES if x != "P3"]


def contrast(case, task, seed):
    paths = [case / (name + "_2") / "result.json" for name in ("P3", "P3Blind")]
    if not all(p.exists() for p in paths):
        return None
    a, b = map(c.read, paths)
    if b["images"]:
        raise RuntimeError("Blind repair received images")
    return {
        "task": task,
        "seed": seed,
        "vision_images": a["images"],
        "blind_images": b["images"],
        "patch_changed": a["steps"] != b["steps"] if a["steps"] and b["steps"] else None,
        "vision_success": a["success"],
        "blind_success": b["success"],
    }


def manifest():
    with patch.dict(os.environ):
        parent = c.verify()
    paths = [
        *HERE.glob("*.py"),
        *(HERE.parent / "p3").glob("*.py"),
        HERE.parent / "planner_fallback.py",
        HERE.parent / "v3_motion.py",
        *(HERE.parent / "aware").glob("*.py"),
        c.ROOT / "envs/_base_task.py",
        HERE.parent / "run_final7.sh",
        HERE.parent / "sol_batch.py",
        *(HERE.parent / "param").glob("*.py"),
        c.ROOT / "envs/utils/create_actor.py",
        c.ROOT / "envs/utils/transforms.py",
        HERE.parent / "skill_program.py",
        c.ROOT / "envs/utils/action.py",
    ]
    src = {str(f.relative_to(c.ROOT)): c.sha(f) for f in paths if not f.name.startswith("test_")}
    return {
        "parent_hash": c.sha(c.LOCK),
        "sources": {**parent["sources"], **src},
        "cards": {t: sk.repair_card(t, True) for t in TEST},
        "models": [parent["model_alias"], sol.MODEL],
        "extended_cards": {t: sk.repair_card(t, True) for t in TEST},
        "semantic_cards": {t: repair.semantic.card(t, True) for t in TEST},
        "temperature": parent["temperature"],
        "ctx": parent["context"],
        "K": c.K,
        "samples": parent["sample_seed"],
        "max_tokens": 512,
        "max_images_per_call": 2,
        "request_timeout": c.MODEL_TIMEOUT,
        "reset": parent["reset"],
        "smooth": "bounded equivalent joint angles + v3_motion.smooth",
        "max_steps": sk.LIMIT,
        "methods": MODES,
        "development": DEV,
        "test": TEST,
        "paired": PAIRS,
        "search": None,
        "direct": "one model call; no scoring, ranking or search",
    }


def protocol(dev):
    frozen = c.read(LOCK)
    if frozen != json.loads(json.dumps(manifest())):
        raise RuntimeError("Protocol drift")
    provider = os.environ.get("OBJECT_MODEL", "sol")
    if provider == "sol":
        solcfg, _url = sol.setup()
        frozen.update(ctx=None, samples="provider sampling", endpoint_hash=solcfg["endpoint_hash"])
        model = sol.MODEL
    else:
        c.setup()
        model = e.MODEL
    return dict(
        frozen,
        seeds=DEV if dev else TEST,
        modes=list(MODES),
        split="dev" if dev else "test",
        provider=provider,
        model=model,
    )


def render(root, data):
    md = []
    html = [rp.STYLE, "<title>P3 Physical Repair</title>"]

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

    line(f"# P3 Physical Repair · {root.name} · {data['completed']}/{data['target']}")
    line(
        "同一首稿和全技能接口。B1 只执行首稿，其余最多三轮。B2 日志，B3 日志及末动作前后帧，Resample 独立重采样。P3Blind 仅去掉修复阶段的视觉反馈。"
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
        + "。初始观测另耗时 {:.2f} 秒。".format(data["observation_s"])
    )
    line("按相同场景配对，差值为 A 减 B。双侧精确 McNemar，每个范围六组比较做 Holm 校正。")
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
        "同一程序下的视觉消融和第一次实际编辑见 first_edits.csv。各轮参数、技能使用和拒绝原因见 patches.csv。"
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

                    def load(name, default=None, d=d):
                        return c.read(d / name) if (d / name).exists() else default

                    info = load("verified.json", {})
                    p = load("effects.json")
                    records.append(
                        {
                            "task": task,
                            "seed": seed,
                            "method": m,
                            "k": i,
                            "status": r["status"],
                            "kind": info.get("kind"),
                            "effect_checks": None if p is None else len(p),
                            "new_skill": any(
                                o.name in sk.BASE
                                for step in (r["steps"] or [])
                                for o in sk.parse(task, step)
                            ),
                            "reason": info.get("reason"),
                            "patch": info.get("patch"),
                            "physical": load("physical.json"),
                            "stages": load("stages.json"),
                            "spatial": load("feedback.json", {}).get("workspace"),
                            "error": load("rejected.json"),
                            "steps": r["steps"],
                        }
                    )
            for a, b in PAIRS:
                x, y = [c.sequence(case, m)[0] for m in (a, b)]
                if min(len(x), len(y)) > 1:
                    edits.append(
                        {
                            "task": task,
                            "seed": seed,
                            "full": a,
                            "control": b,
                            "changed": x[1]["steps"] != y[1]["steps"],
                            "full_result": x[1]["status"],
                            "control_result": y[1]["status"],
                        }
                    )
    rp.csvfile(root / "patches.csv", records, ["task", "seed", "method"])
    rp.csvfile(root / "first_edits.csv", edits, ["task", "seed", "full"])
    from .analysis import breakdown

    breakdown(root, data, table, line)
    c.write(root / "index.html", "\n".join(html))
    c.write(root / "report.md", "\n".join(md))


def bind(ctx, root, cfg):
    def verify():
        if (root / "protocol.json").exists() and c.read(root / "protocol.json") != cfg:
            raise RuntimeError("Run mismatch")
        return cfg

    for mod in (c, e, cli):
        for key, value in {"OUT": root, "MODES": MODES, "SPLIT": cfg["seeds"]}.items():
            ctx.enter_context(patch.object(mod, key, value))
    for mod, key, value in [
        (cli, "verify", verify),
        (cli, "LOCK", LOCK),
        (cli, "TASKS", list(cfg["seeds"])),
        (e, "verify", verify),
        (e, "compile_plan", sk.compile_plan),
        (e, "generate", repair.generate),
        (e, "execute", motion.execute),
        (rp, "PAIRS", PAIRS),
        (rp, "render", render),
        (rp, "contrast", contrast),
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
    root = BASE / (
        "final7_" + os.environ.get("OBJECT_MODEL", "sol") + ("_dev" if dev else "_test80")
    )
    cfg = protocol(dev)
    with ExitStack() as ctx:
        bind(ctx, root, cfg)
        if cfg["provider"] == "sol":
            for module, key, val in [
                (e, "MODEL", sol.MODEL),
                (e, "URL", os.environ["OPENAI_BASE_URL"]),
                (repair, "official", sol.api),
                (cli, "check_server", lambda: print("Sol configuration checked locally")),
            ]:
                ctx.enter_context(patch.object(module, key, val))
            if sys.argv[1:2] == ["check"]:
                return cli.check_server()
        print("Model", cfg["model"], "protocol", c.digest(cfg))
        if sys.argv[1:2] == ["worker"]:
            return e.run(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
        popen = subprocess.Popen

        def launch(args, *a, **kw):
            if "cv_homework.eval80.engine" in args:
                i = args.index("cv_homework.eval80.engine")
                args = [
                    *args[:i],
                    "cv_homework.final7.run",
                    *(["--dev"] if dev else []),
                    "worker",
                    *args[i + 1 :],
                ]
            return popen(args, *a, **kw)

        with patch.object(subprocess, "Popen", launch):
            cli.main()


if __name__ == "__main__":
    main()
