import hashlib
import json
import os
import subprocess
from pathlib import Path

from cv_homework import v9_suite as v9

from . import stack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE.parent / "outputs" / "course_test80"
LOCK = HERE / "frozen.json"
TASKS = [stack.TASK, "pick_dual_bottles", "handover_block", "click_bell"]
MODES = {
    "B1": "B1",
    "B2": "B2",
    "B3": "B3",
    "Resample": "Resample",
    "V8": "Ours",
    "V9-no-vision": "NoVision",
    "V9": "V9",
}
SPLIT = {task: list(range(81001 + 20 * i, 81021 + 20 * i)) for i, task in enumerate(TASKS)}
# Superset of previous development/validation seeds (including reserved scenarios).
RESERVED = set(range(0, 604))
SIM_TIMEOUT = 300
MODEL_TIMEOUT = 90
GEN_TIMEOUT = 135
K = 3


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + str(os.getpid()) + ".tmp")
    with tmp.open("w") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def setup():
    os.environ.update(
        ROBOTWIN_PLANNER="mplib",
        ROBOTWIN_MPLIB_PLANNER="mplib_RRT",
        ROBOTWIN_MPLIB_DIRECT_ONLY="1",
        ROBOTWIN_RENDERER="dozen",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RT_FALLBACK="0",
    )
    v9.configure()


def protocol():
    setup()
    cfg = v9.protocol()
    sources = cfg["sources"]
    for p in [
        *HERE.glob("*.py"),
        *(ROOT / "envs" / f"{task}.py" for task in TASKS),
        HERE.parent / "run_eval80.sh",
        ROOT / "description/task_instruction/stack_blocks_two.json",
        ROOT / "envs/utils/actor_utils.py",
        ROOT / "envs/robot/robot.py",
    ]:
        if p.name != "test_batch.py":
            sources[str(p.relative_to(ROOT))] = sha(p)
    with stack.bind():
        cards = {t: stack.prompt(t) for t in TASKS}
        ops = {t: {k: v.code for k, v in stack.catalog(t).items()} for t in TASKS}
    flat = sum(SPLIT.values(), [])
    if len(set(flat)) != 80 or RESERVED.intersection(flat):
        raise ValueError("Split collision")
    cfg.update(
        goals={**v9.GOALS, stack.TASK: stack.GOAL},
        modes=list(MODES),
        aliases=MODES,
        seeds=SPLIT,
        split="held-out configurations of four known tasks",
        K=K,
        excluded_seed_interval=[0, 603],
        cards=cards,
        operations=ops,
        checkpoint="ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
        context=131072,
        evidence="paired first repair shortlist and selection comparisons",
        generation_timeout=GEN_TIMEOUT,
        timeout=SIM_TIMEOUT,
        request_timeout=MODEL_TIMEOUT,
        prompt_sha256=digest(
            [
                cards,
                {
                    k: h
                    for k, h in sources.items()
                    if k.endswith(
                        (
                            "stack.py",
                            "v2_skills.py",
                            "course8.py",
                            "course8_edit.py",
                            "v9_suite.py",
                            "v9_search.py",
                            "v2_effects.py",
                        )
                    )
                },
            ]
        ),
        reset="fresh environment, seed all RNGs, compare 3 initial PNG hashes",
        model_alias=v9.MODEL,
        endpoint=v9.URL,
        planner_config="demo_clean",
        paired="two-sided exact McNemar with Holm adjustment within each scope",
        inference="shared initial, per-attempt seeds, single request, no retry",
    )
    return cfg


def freeze():
    if LOCK.exists():
        raise RuntimeError("Already frozen")
    p = protocol()
    p["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write(LOCK, p)


def verify():
    frozen = read(LOCK)
    expected = protocol()
    if {k: v for k, v in frozen.items() if k != "commit"} != expected:
        mismatch = [k for k, v in expected["sources"].items() if frozen["sources"].get(k) != v]
        raise RuntimeError(
            f"Frozen protocol drift {mismatch}. Restore frozen files before continuing."
        )
    if (OUT / "protocol.json").exists() and read(OUT / "protocol.json") != frozen:
        raise RuntimeError("Output directory belongs to another experiment")
    return frozen


def cases():
    return [(t, n) for t in TASKS for n in SPLIT[t]]


def case_dir(t, n):
    return OUT / f"{t}_{n}"


def trial_dir(case, m, k):
    return case / ("initial" if k == 1 else f"{MODES[m]}_{k}")


def sequence(case, m):
    seq = []
    for k in range(1, 2 if m == "B1" else K + 1):
        p = trial_dir(case, m, k) / "result.json"
        if not p.exists():
            return seq, False
        t = read(p)
        seq.append(t)
        if t["success"]:
            break
    return seq, True


def todo(task, seed, modes):
    case = case_dir(task, seed)
    for mode in modes:
        seq, done = sequence(case, mode)
        if not done:
            return mode, len(seq) + 1
    return None
