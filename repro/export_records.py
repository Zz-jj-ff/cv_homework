"""Export only public model messages, code and action metadata. No service config or raw logs."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def snapshot(root, dest):
    root = root.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    images = dest / "rgb"
    images.mkdir()
    records = {}
    for row in csv.DictReader((root / "attempts.csv").open(encoding="utf8")):
        case = row["task"] + "_" + row["seed"]
        folder = row["folder"]
        d = root / case / folder
        reset = read(root / case / "observation/reset.json")
        rec = records.setdefault(case, {"reset_sha256": reset, "trials": {}})
        messages = read(d / "model_input.json")
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError(d)
        content = messages[0]["content"]
        prompt = content if isinstance(content, str) else content[0]["text"]
        scope = read(d / "input_scope.json")
        if sha(json.dumps(prompt, sort_keys=True).encode()) != scope["prompt_hash"]:
            raise ValueError(d)
        refs = []
        for part in [] if isinstance(content, str) else content[1:]:
            p = Path(part["file"]).resolve()
            if (
                part["type"] != "image_reference"
                or not p.is_relative_to(root / case)
                or p.suffix != ".png"
            ):
                raise ValueError(d)
            data = p.read_bytes()
            name = sha(data) + ".png"
            if not (images / name).exists():
                (images / name).write_bytes(data)
            refs.append(
                {"source": p.relative_to(root / case).as_posix(), "rgb": "rgb/" + name}
            )
        trial = {
            "scope": scope,
            "user": prompt,
            "images": refs,
            "response": (d / "model_response.txt").read_text(),
        }
        if (d / "execution.json").exists():
            run = read(d / "execution.json")
            actual = {
                k: sha((d / v).read_bytes()) for k, v in run["initial_frames"].items()
            }
            if (
                actual != reset
                or read(d / "reset.json") != reset
                or run["seed"] != int(row["seed"])
                or run["failure_category"] != row["status"]
                or str(run["task_success"]) != row["success"]
                or not run["setup_finished"]
                or run["exception"] is not None
            ):
                raise ValueError(d)
            policy = (d / "policy.py").read_text()
            if sha(policy.encode()) != read(d / "submitted.json")["sha"]:
                raise ValueError(d)
            trial.update(
                policy=policy,
                outcome={
                    k: run[k]
                    for k in ("task_success", "failure_category", "plan_failure_index")
                },
                reset_sha256=actual,
                events=[
                    {
                        k: ev[k]
                        for k in (
                            "index",
                            "action",
                            "before",
                            "after",
                            "started_at_unix",
                            "finished_at_unix",
                            "move_returned",
                            "plan_success",
                        )
                    }
                    for ev in run["events"]
                ],
            )
        for f in ("rejected", "feedback", "stages", "ledger"):
            if (d / (f + ".json")).exists():
                trial[f] = read(d / (f + ".json"))
        if (d / "change.diff").exists():
            trial["diff"] = (d / "change.diff").read_text()
        rec["trials"][folder] = trial
    for case, rec in records.items():
        text = json.dumps(rec, indent=2, ensure_ascii=False)
        if re.search(
            r"/pfs/|/mnt_|/root/|/home/|sk-[a-zA-Z0-9_-]{18,}|Bearer |https?://|API_KEY",
            text,
        ):
            raise ValueError(case)
        (dest / (case + ".json")).write_text(text + "\n", encoding="utf8")
    print(len(records), "scenes,", len(list(images.glob("*.png"))), "unique PNGs")


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]), Path(sys.argv[2]))
