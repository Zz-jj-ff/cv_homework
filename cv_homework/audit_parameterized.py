"""Read-only compatibility and parameter audit, independent of evaluation."""

from collections import Counter

from .eval80.common import read, sha, stack, write
from .eval80.report import csvfile
from .param import skills as sk
from .param.run import BASE, protocol
from .param.test_skills import coverage

OUT = BASE / "param_audit"


def audit():
    cfg = protocol(True)
    fields = coverage()
    assert all(r["passed"] == r["checks"] for r in fields)
    csvfile(OUT / "fields.csv", fields, ["skill"])
    rows = []
    for task in sk.GOAL:
        for name, entry in stack.catalog(task).items():
            token = sk.normalize(task, [name])[0]
            assert sk.compile_plan(task, [name]) == sk.compile_plan(task, [token])
            rows.append(
                dict(
                    version="V2-V10",
                    task=task,
                    name=name,
                    legacy=entry.code,
                    token=token,
                    adapter="parameterized",
                )
            )
        for name, expr in sk.v1.SKILLS.get(task, {}).items():
            seq = ["present_left", "grasp_right", name] if name == "release_left" else [name]
            sk.legacy_python(task, seq)
            rows.append(
                dict(
                    version="V1",
                    task=task,
                    name=name,
                    legacy=expr,
                    token=None,
                    adapter="isolated legacy compiler only",
                )
            )
    csvfile(OUT / "legacy.csv", rows, ["name"])
    write(
        OUT / "registry.json",
        dict(skills=sk.R, objects=sk.NAMES, targets=sk.TARGETS, cards=cfg["cards"]),
    )
    seen = []
    for source in ("v9_dev", "v10_dev"):
        for path in sorted((BASE / source).glob("*_*/*/steps.json")):
            task = path.parent.parent.name.rsplit("_", 1)[0]
            if task not in sk.GOAL:
                continue
            steps = read(path)
            converted = sk.normalize(task, steps)
            assert sk.compile_plan(task, steps) == sk.compile_plan(task, converted)
            seen.append(
                dict(
                    source=source, task=task, program=str(path.relative_to(BASE)), steps=len(steps)
                )
            )
    csvfile(OUT / "old_programs.csv", seen, ["source"])
    old = read(BASE / "v9_dev/protocol.json")
    motion = sha(BASE.parent / "v3_motion.py")
    assert old["sources"]["cv_homework/v3_motion.py"] == motion
    report = dict(
        skills=len(sk.R),
        fields=len(fields),
        boundary_checks=sum(x["checks"] for x in fields),
        names=Counter(x["version"] for x in rows),
        old_programs=Counter(x["source"] for x in seen),
        motion_sha256=motion,
    )
    write(OUT / "summary.json", report)
    print(report)


if __name__ == "__main__":
    audit()
