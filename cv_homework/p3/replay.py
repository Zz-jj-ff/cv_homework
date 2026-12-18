"""Read-only replay of failed P2 feedback. No model or simulator calls."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from cv_homework.aware import effects, guidance, repair
from cv_homework.eval80.common import read

from . import evidence
from . import repair as p3


def replay(root):
    for case in sorted(root.iterdir()):
        if not (case / "initial/result.json").exists():
            continue
        task, seed = case.name.rsplit("_", 1)
        for d in sorted(case.glob("*_[23]")):
            if not (d / "result.json").exists():
                continue
            folders = ["initial"] + ([d.name[:-1] + "2"] if d.name.endswith("3") else [])
            seq = [dict(read(case / f / "result.json"), folder=str(case / f)) for f in folders]
            with (
                tempfile.TemporaryDirectory(
                    dir=Path(__file__).resolve().parents[2] / ".object_tmp"
                ) as tmp,
                patch.object(effects, "review", evidence.checked),
                patch.object(guidance, "review", evidence.checked),
            ):
                out = Path(tmp) / "attempt"
                out.mkdir()
                (out.parent / "observation").symlink_to(case / "observation")
                h, log, refs = repair.context(task, seq, out, True, True)
                p3.augment(task, seq, out, h[-1], log, "P3")
                text = p3.prompt(task, h, log, True, refs)
                yield seed, d.name, log, text


if __name__ == "__main__":
    cases = list(replay(Path(__file__).resolve().parents[1] / "outputs/aware_sol_dev"))
    for seed, mode, log, text in cases:
        if mode == "Full_3":
            print(
                seed,
                len(text),
                log.get("workspace"),
                log.get("native_stage"),
                [r["observed"] for r in log.get("visual_contract", [])],
            )
    print("cases", len(cases), "max_chars", max(len(x[-1]) for x in cases))
