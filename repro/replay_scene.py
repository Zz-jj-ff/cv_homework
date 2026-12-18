"""Replay submitted code from the public archive, without contacting a model."""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="stack_blocks_two_89009")
    parser.add_argument("--trials", nargs="+", default=["initial", "P3_2", "P3_3"])
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root))
    from cv_homework import run_agent
    from cv_homework.aware.skills import compile_plan
    from cv_homework.eval80 import common as c
    from cv_homework.eval80 import engine, stack
    from cv_homework.final7 import motion

    os.environ.update(
        ROBOTWIN_PLANNER="mplib",
        ROBOTWIN_MPLIB_PLANNER="mplib_RRT",
        ROBOTWIN_MPLIB_DIRECT_ONLY="1",
        ROBOTWIN_RENDERER="dozen",
        RT_FALLBACK="0",
    )
    data = Path(__file__).resolve().parents[1] / "evidence/final7/records"
    if args.case not in {p.stem for p in data.glob("*.json")}:
        raise ValueError(args.case)
    record = json.loads((data / (args.case + ".json")).read_text())
    task, seed = args.case.rsplit("_", 1)
    with (data.parent / "attempts.csv").open(encoding="utf8") as f:
        expected = {
            r["folder"]: r["status"] for r in csv.DictReader(f)
            if r["task"] == task and r["seed"] == seed
        }
    base = root / "cv_homework/outputs/offline_playback"
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=base))
    print(tmp, flush=True)
    with stack.bind(), patch.object(run_agent, "save", c.write):
        for name in args.trials:
            trial = record["trials"][name]
            if "policy" not in trial:
                raise ValueError(f"{name} was rejected before simulation")
            dest = tmp / name
            dest.mkdir()
            # Interpret only validated literal skill commands, never exec arbitrary source.
            from cv_homework.aware.skills import decode_node

            with patch.object(run_agent, "ALLOWED", {"move", "skill"}):
                steps = [
                    decode_node(stmt.value)
                    for stmt in run_agent.parse_function(trial["policy"]).body
                ]
            code = compile_plan(task, steps)
            if code != trial["policy"]:
                raise ValueError("Unexpected program format")
            result = motion.execute(task, int(seed), dest, code)
            engine.check_reset(dest, result, record["reset_sha256"])
            if result["failure_category"] != expected[name]:
                raise ValueError(f"{name} expected {expected[name]}, got {result['failure_category']}")
            print(name, result["failure_category"], "reset matched", flush=True)


if __name__ == "__main__":
    main()
