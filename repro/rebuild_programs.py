"""Rebuild Final7 submissions from archived replies, without API calls or a simulator."""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def main():
    sys.path.insert(0, str(Path.cwd()))
    from cv_homework import run_agent
    from cv_homework.eval80 import stack
    from cv_homework.final7 import repair

    root = Path(__file__).resolve().parents[1] / "evidence/final7/records"
    compiled = rejected = 0
    with stack.bind():
        for path in sorted(root.glob("*.json")):
            task, seed = path.stem.rsplit("_", 1)
            trials = json.loads(path.read_text())["trials"]
            with tempfile.TemporaryDirectory() as tmp:
                results = {}
                for name in sorted(trials, key=lambda x: (x != "initial", x)):
                    trial = trials[name]
                    dest = Path(tmp) / name
                    dest.mkdir()
                    mode, num = ("B1", "1") if name == "initial" else name.rsplit("_", 1)
                    k = int(num)
                    seq = [results["initial"]] if k > 1 else []
                    if k == 3:
                        seq.append(results[mode + "_2"])
                    history = []
                    if seq and mode != "Resample":
                        history = repair.base.context(task, seq, dest, False, False)[0]
                    # Replay the recorded observations and stop ledger. Do not rerun vision.
                    inputs = (history, trial.get("ledger", []), trial["user"], [])
                    obj = run_agent.json_reply(trial["response"])
                    with (
                        patch.object(repair, "prepare", return_value=inputs),
                        patch.object(repair.b.v2_model, "ask", return_value=obj),
                    ):
                        try:
                            steps, code = repair.generate(task, int(seed), dest, mode, k, seq, [])
                        except ValueError:
                            err = json.loads((dest / "rejected.json").read_text())
                            if trial.get("rejected") != err or "policy" in trial:
                                raise
                            rejected += 1
                            steps = None
                        else:
                            if code != trial.get("policy"):
                                raise ValueError(f"Program mismatch: {path.stem}/{name}")
                            compiled += 1
                    results[name] = {"folder": name, "steps": steps}
    if (compiled, rejected) != (396, 7):
        raise ValueError((compiled, rejected))
    print(f"Matched {compiled} compiled policies and {rejected} rejections.")


if __name__ == "__main__":
    main()
