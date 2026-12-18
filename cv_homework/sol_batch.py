"""Isolated Sol full evaluation. No local model server."""

import os
import sys
import subprocess
import hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from cv_homework.param import run as batch, repair
from cv_homework.eval80 import cli, engine, common as c

MODEL = "gpt-6.1-sol"
ROOT = batch.BASE / "param_sol_test80"


def setup():
    # Parent hash verification configures local Qwen. Restore all provider settings.
    with patch.dict(os.environ):
        cfg = batch.protocol(False)
    url = os.environ["OPENAI_BASE_URL"]
    if not url.startswith("https://") or any(
        os.getenv(k + "_MODEL") != MODEL or not os.getenv(k + "_API_KEY")
        for k in ("VLM", "OPENAI")
    ):
        raise RuntimeError("Check Sol API settings")
    os.environ.update(
        VLM_BASE_URL=url,
        OPENAI_MAX_RETRIES="0",
        VLM_MAX_RETRIES="0",
        VLM_DIAG_MAX_TOKENS="512",
        VLM_TEXT_MAX_CHARS="6000",
        CV_MAX_REQUESTS="1",
        VLM_TIMEOUT="90",
        OPENAI_TIMEOUT="90",
        ROBOTWIN_PLANNER="mplib",
        ROBOTWIN_MPLIB_PLANNER="mplib_RRT",
        ROBOTWIN_MPLIB_DIRECT_ONLY="1",
        ROBOTWIN_RENDERER="dozen",
        RT_FALLBACK="0",
    )
    cfg.update(
        model=MODEL,
        ctx=None,
        samples="provider default, no sampling seed",
        response_format="json_object, no GBNF",
        endpoint_hash=hashlib.sha256(url.encode()).hexdigest(),
        split="sol_test80",
    )
    for path in [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("run_sol.sh"),
    ]:
        cfg["sources"][str(path.relative_to(c.ROOT))] = c.sha(path)
    return cfg, url


original = repair.official


def api(*args, **kw):
    kw.pop("extra_body", None)
    kw.pop("seed", None)
    kw["response_format"] = {"type": "json_object"}
    return original(*args, **kw)


def main():
    cfg, url = setup()

    def check():
        print(MODEL, "configuration verified locally, no API probe")

    with ExitStack() as ctx:
        batch.bind(ctx, ROOT, cfg)
        for obj, key, val in [
            (engine, "MODEL", MODEL),
            (engine, "URL", url),
            (repair, "official", api),
            (cli, "check_server", check),
        ]:
            ctx.enter_context(patch.object(obj, key, val))
        if sys.argv[1:2] == ["worker"]:
            return engine.run(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
        if sys.argv[1:] == ["check"]:
            return check()
        popen = subprocess.Popen

        def launch(args, *a, **kw):
            if isinstance(args, list) and "cv_homework.eval80.engine" in args:
                i = args.index("cv_homework.eval80.engine")
                args = [*args[:i], "cv_homework.sol_batch", "worker", *args[i + 1 :]]
            return popen(args, *a, **kw)

        print(MODEL, "Sol protocol SHA256", repair.digest(cfg))
        with patch.object(subprocess, "Popen", launch):
            cli.main()


if __name__ == "__main__":
    main()
