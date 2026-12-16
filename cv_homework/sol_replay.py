"""One Sol repair per saved development failure/method. No simulation."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch
from cv_homework.param import repair as r, skills
from cv_homework.eval80.common import read, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=[601, 602, 603], default=[601]
    )
    p.add_argument("--methods", nargs="+", choices=list(r.MODES), default=["Direct"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    model = "gpt-6.1-sol"
    url = os.getenv("OPENAI_BASE_URL", "")
    if not args.dry_run and (
        not url.startswith("https://")
        or any(
            os.getenv(k + "_MODEL") != model or not os.getenv(k + "_API_KEY")
            for k in ("VLM", "OPENAI")
        )
    ):
        raise SystemExit("Check Sol API configuration and HTTPS")
    os.environ.update(
        VLM_BASE_URL=url,
        OPENAI_MAX_RETRIES="0",
        VLM_MAX_RETRIES="0",
        VLM_DIAG_MAX_TOKENS="512",
        VLM_TEXT_MAX_CHARS="6000",
        CV_MAX_REQUESTS="1",
        VLM_TIMEOUT="90",
        OPENAI_TIMEOUT="90",
    )
    original = r.official

    def api(*a, **kw):
        kw.pop("extra_body", None)
        kw.pop("seed", None)
        kw["response_format"] = {"type": "json_object"}
        return original(*a, **kw)

    root = Path(__file__).resolve().parent / "outputs"
    for seed in args.seeds:
        case = f"handover_block_{seed}"
        src = root.parent / "replay_data" / case
        steps = skills.normalize(skills.HAND, read(src / "steps.json"))
        assert read(src / "execution.json")["failure_category"] == "task_failure"
        seq = [dict(folder=str(src), steps=steps)]
        for mode in args.methods:
            d = root / "param_sol_replay" / case / mode
            d.mkdir(parents=True, exist_ok=True)
            if (d / "result.json").exists():
                print(seed, mode, read(d / "result.json"))
                continue
            if args.dry_run:
                h, log, refs = r.context(skills.HAND, seq, d, mode in r.VISUAL)
                print(model, seed, mode, "images", len(refs), "ready (no request)")
                continue
            with (
                patch.object(r.b.v2_model, "ENDPOINT", url),
                patch.object(r.b.v2_model, "MODEL", model),
                patch.object(r, "official", api),
            ):
                try:
                    new, _ = r.generate(skills.HAND, seed, d, mode, 2, seq, [])
                    result = dict(valid=True, steps=new)
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    if not (d / "raw.json").exists():
                        raise
                    result = dict(valid=False, error=str(exc)[:160])
                write(d / "result.json", result)
                print(seed, mode, result)


if __name__ == "__main__":
    main()
