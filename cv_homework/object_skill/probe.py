"""Development-only mechanical probes. No policy generation or search. Separate seeds."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from cv_homework.eval80 import common as c
from cv_homework.eval80 import engine, report, stack

from . import runtime
from . import skills as sk

ROOT = Path(__file__).resolve().parents[1] / "outputs/object_probes"
CASES = ("direct", "rrt", "staged", "yaw_plus", "yaw_minus", "split_release", "local_grasp")


def script(kind, arm):
    # Partial pick-and-release, no complete task or solution.
    prefix = [f"grasp {arm} red", f"lift {arm}"]
    target = f"{arm} red center"
    if kind in ("direct", "rrt"):
        return prefix + ["place " + target]
    if kind == "split_release":
        return prefix + ["transport_relative " + target, f"open_gripper {arm}"]
    if kind == "local_grasp":
        prefix[0] = f"grasp_relative {arm} red x=0.008"
    return prefix + [
        "place_relative "
        + target
        + {"yaw_plus": " yaw=0.25", "yaw_minus": " yaw=-0.25"}.get(kind, "")
    ]


def one(seed, arm, kind, d):
    c.setup()
    os.environ["ROBOTWIN_MPLIB_DIRECT_ONLY"] = "0" if kind == "rrt" else "1"
    with stack.bind():
        steps = sk.normalize(sk.STACK, script(kind, arm))
        c.write(d / "steps.json", steps)
        rec = runtime.execute(sk.STACK, seed, d, sk.compile_plan(sk.STACK, steps, d))
        engine.check_reset(d, rec)
        c.write(
            d / "probe.json",
            dict(
                seed=seed,
                arm=arm,
                variant=kind,
                planner_stop=rec.get("plan_failure_index"),
                exception=(rec.get("exception") or {}).get("type"),
                returned=[x.get("move_returned") for x in rec["events"]],
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", choices=range(81901, 81905), default=[81901])
    p.add_argument("--arms", nargs="+", choices=["left", "right"], default=["left", "right"])
    p.add_argument("--variants", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--one", action="store_true")
    args = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for arm in args.arms:
            for kind in args.variants:
                d = ROOT / f"{seed}_{arm}_{kind}"
                d.mkdir(exist_ok=True)
                if args.one:
                    return one(seed, arm, kind, d)
                if not (d / "probe.json").exists():
                    print(d.name, flush=True)
                    subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "cv_homework.object_skill.probe",
                            "--one",
                            "--arms",
                            arm,
                            "--seeds",
                            str(seed),
                            "--variants",
                            kind,
                        ],
                        check=True,
                        timeout=360,
                    )
                print(c.read(d / "probe.json"))
    rows = []
    refs = {}
    for path in sorted(ROOT.glob("*/probe.json")):
        row = c.read(path)
        reset = c.read(path.parent / "reset.json")
        row["reset_consistent"] = refs.setdefault(row["seed"], reset) == reset
        rows.append(row)
    report.csvfile(ROOT / "summary.csv", rows, ["seed", "arm", "variant"])


if __name__ == "__main__":
    main()
