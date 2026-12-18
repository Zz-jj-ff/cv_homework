"""Offline branch-boundary audit on archived development observations."""

import tempfile
from collections import Counter
from pathlib import Path

from cv_homework.eval80.common import read

from .repair import prepare


def audit():
    root = Path(__file__).resolve().parents[1] / "outputs/p3_sol_dev"
    counts = Counter()
    peak = 0
    for case in sorted(root.iterdir()):
        if not (case / "initial/result.json").exists():
            continue
        task = case.name.rsplit("_", 1)[0]
        images = [
            case / "observation" / ("initial_cam_" + cam + ".png") for cam in ("head", "left_wrist")
        ]
        for d in case.glob("P3_[23]"):
            seq = [
                dict(read(case / f / "result.json"), folder=str(case / f))
                for f in (["initial"] if d.name.endswith("2") else ["initial", "P3_2"])
            ]
            with tempfile.TemporaryDirectory(dir=root.parents[2] / ".object_tmp") as tmp:
                base = Path(tmp)
                (base / "observation").symlink_to(case / "observation")
                _, _, first, _ = prepare(task, [], base / "initial", "B1", images)
                for mode in ("B2", "B3", "Resample", "P2", "P3Blind", "P3"):
                    out = base / mode
                    out.mkdir()
                    _, _, text, refs = prepare(task, seq, out, mode, images)
                    if mode in ("B2", "P3Blind"):
                        assert not refs and not any(
                            k in text
                            for k in (
                                "head_RGB_before_after_step",
                                "initial_image_side",
                                "visual_contract",
                                "image_plane_only",
                                "possible relative slip",
                                "RGB_heuristics_unconfirmed",
                            )
                        )
                        assert not (out / "scan.json").exists()
                    if mode == "Resample":
                        assert (
                            text == first
                            and refs == images
                            and not (out / "feedback.json").exists()
                        )
                    if mode == "B3":
                        assert not (out / "scan.json").exists() and len(refs) <= 2
                    peak = max(peak, len(text))
                    counts[mode] += 1
    print(counts, peak)


if __name__ == "__main__":
    audit()
