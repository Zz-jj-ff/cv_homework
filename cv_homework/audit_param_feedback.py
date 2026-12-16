"""Offline evidence isolation check. Reads only V9 development executions."""

from pathlib import Path

from cv_homework.eval80.common import read, write
from cv_homework.param import repair, skills


def main():
    out = Path(__file__).resolve().parent / "outputs"
    rows = []
    for src in sorted((out / "v9_dev").glob("*_60[123]/initial")):
        if not (src / "execution.json").exists():
            continue
        result = read(src / "execution.json")
        if result["failure_category"] == "success":
            continue
        task = src.parent.name.rsplit("_", 1)[0]
        steps = skills.normalize(task, read(src / "steps.json"))
        seq = [dict(steps=steps, folder=str(src))]
        root = out / "param_audit" / "feedback" / src.parent.name
        row = dict(case=src.parent.name, status=result["failure_category"])
        for visual in [False, True]:
            name = "Direct" if visual else "DirectBlind"
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            history, log, refs = repair.context(task, seq, d, visual)
            prompt = repair.prompt(task, history, log, [], refs)
            if not visual:
                assert not refs and set(log) <= set(repair.b.feedback(result)) | {
                    "prior",
                    "issues",
                    "risks",
                    "links",
                }
            else:
                assert all(p.is_file() for p in refs)
                if result["events"] and all(
                    len(result["events"][0][k]) == 3 for k in ["before", "after"]
                ):
                    assert len(refs) == 2 and "image_plane_only" in log
            row[name] = dict(
                images=len(refs), chars=len(prompt), index=log.get("head_RGB_before_after_step")
            )
        rows.append(row)
    write(out / "param_audit" / "feedback.json", rows)
    print(
        len(rows),
        "failures",
        sum(x["Direct"]["images"] == 2 for x in rows),
        "pairs",
        sum(x["DirectBlind"]["images"] for x in rows),
        "blind images",
    )


if __name__ == "__main__":
    main()
