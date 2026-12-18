"""Check the public per-attempt archive against the CSV ledger. Standard library only."""

import ast
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "evidence/final7"
ROOT = DATA / "records"


def check(ok, where):
    if not ok:
        raise ValueError(where)


def main():
    protocol = json.loads((DATA / "protocol.json").read_text())
    seeds = {s for group in protocol["seeds"].values() for s in group}
    for p in (DATA.parent / "history").glob("*/instances.csv"):
        with p.open() as f:
            check(seeds.isdisjoint(int(row["seed"]) for row in csv.DictReader(f)), p)
    check(
        seeds.isdisjoint(
            s for group in protocol["development"].values() for s in group
        ),
        "split",
    )
    records = {p.stem: json.loads(p.read_text()) for p in ROOT.glob("*.json")}
    seen = set()
    images = set()
    n_frames = n_policy = n_events = 0
    with (DATA / "attempts.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            scene = r["task"] + "_" + r["seed"]
            name = r["folder"]
            key = scene + "/" + name
            rec = records[scene]
            t = rec["trials"][name]
            seen.add(key)
            text = t["user"]
            scope = t["scope"]
            check(
                hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest()
                == scope["prompt_hash"],
                key,
            )
            check(
                len(text) == scope["chars"] <= 6000
                and len(t["images"]) == scope["images"] == int(r["images"]) <= 2,
                key,
            )
            check(
                t["response"].strip()
                and r["calls"] == r["sent"] == r["returned"] == "1",
                key,
            )
            if name.startswith(("B2_", "P3Blind_")):
                check(
                    not t["images"]
                    and not any(
                        k in text
                        for k in (
                            "visual_contract",
                            "image_plane_only",
                            "initial_image_side",
                            "head_RGB_before_after_step",
                            "RGB_heuristics_unconfirmed",
                            "possible_crossings",
                            '"alarm":',
                        )
                    ),
                    key,
                )
            if name.startswith("Resample_"):
                first = rec["trials"]["initial"]
                check(
                    first["user"] == text
                    and first["images"] == t["images"]
                    and "feedback" not in t,
                    key,
                )
            for im in t["images"]:
                p = ROOT / im["rgb"]
                check(
                    p.parent == ROOT / "rgb"
                    and hashlib.sha256(p.read_bytes()).hexdigest() == p.stem,
                    key,
                )
                images.add(p)
                n_frames += 1
            if "policy" not in t:
                check("rejected" in t and r["status"] == "invalid_candidate", key)
                continue
            n_policy += 1
            result = t["outcome"]
            failed = [e["index"] for e in t["events"] if e["move_returned"] is False]
            check(
                result["failure_category"] == r["status"]
                and str(result["task_success"]) == r["success"]
                and result["task_success"] == (r["status"] == "success")
                and result["plan_failure_index"] == (failed[0] if failed else None)
                and bool(failed) == (r["status"] == "execution_not_performed"),
                key,
            )
            check(
                len(rec["reset_sha256"]) == 3
                and rec["reset_sha256"] == t["reset_sha256"],
                key,
            )
            steps = ast.literal_eval(r["steps"])
            commands = [f"self.move(self.skill({step!r}))" for step in steps]
            check(
                t["policy"].splitlines()
                == ["def play_once(self):"] + ["    " + x for x in commands],
                key,
            )
            check(len(t["events"]) == len(steps), key)
            for i, event in enumerate(t["events"]):
                check(i == event["index"] and event["action"] == commands[i], key)
                check(event["started_at_unix"] <= event["finished_at_unix"], key)
                n_events += 1
    check(
        seen
        == {
            case + "/" + name for case, row in records.items() for name in row["trials"]
        },
        "coverage",
    )
    check(images == set((ROOT / "rgb").glob("*.png")), "image references")
    print(
        f"Verified {len(seen)} prompts and response entries, {n_policy} programs, {n_events} actions, {n_frames} image references, {len(images)} unique PNGs."
    )


if __name__ == "__main__":
    main()
