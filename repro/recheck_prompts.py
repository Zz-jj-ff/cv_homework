"""Optional audit using the full original frame archive, not just the model inputs."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: recheck_prompts.py PATH_TO_ORIGINAL_FINAL7_OUTPUTS")
    sys.path.insert(0, str(Path.cwd()))
    import cv2
    from cv_homework.eval80 import stack
    from cv_homework.final7 import repair

    cv2.setNumThreads(1)
    source = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parents[1] / "evidence/final7/records"
    count = 0
    with stack.bind():
        for path in sorted(root.glob("*.json")):
            task, _ = path.stem.rsplit("_", 1)
            case = source / path.stem
            trials = json.loads(path.read_text())["trials"]
            start = [case / im["source"] for im in trials["initial"]["images"]]
            for name, trial in trials.items():
                mode, k = ("B1", "1") if name == "initial" else name.rsplit("_", 1)
                previous = ["initial"] if int(k) > 1 else []
                if k == "3":
                    previous.append(mode + "_2")
                with tempfile.TemporaryDirectory() as tmp:
                    dest = Path(tmp) / name
                    dest.mkdir()
                    (dest.parent / "observation").symlink_to(case / "observation", target_is_directory=True)
                    seq = []
                    for folder in previous:
                        (dest.parent / folder).symlink_to(case / folder, target_is_directory=True)
                        seq.append(json.loads((case / folder / "result.json").read_text()))
                    _, ledger, text, refs = repair.prepare(task, seq, dest, mode, start)
                    selected = [
                        (p.resolve().relative_to(case).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in refs
                    ]
                    expected = [(x["source"], Path(x["rgb"]).stem) for x in trial["images"]]
                    if (
                        text != trial["user"]
                        or ledger != trial.get("ledger", [])
                        or selected != expected
                    ):
                        raise ValueError(f"Prompt, ledger or image mismatch: {path.stem}/{name}")
                    count += 1
    if count != 403:
        raise ValueError(count)
    print(f"Matched {count} prompts, selected frames and execution ledgers.")


if __name__ == "__main__":
    main()
