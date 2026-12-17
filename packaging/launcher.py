"""Start the installed lab on the user's own computer."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path


def configure_runtime(directory: Path) -> None:
    cache = directory / "cache"
    temporary = directory / "tmp"
    paths = {
        "IMAGE_CLASSIFIER_LAB_CACHE_DIR": cache,
        "XDG_CACHE_HOME": cache,
        "TORCH_HOME": cache / "torch",
        "MPLCONFIGDIR": cache / "matplotlib",
        "CUDA_CACHE_PATH": cache / "cuda",
        "TRITON_CACHE_DIR": cache / "triton",
        "TORCHINDUCTOR_CACHE_DIR": cache / "torchinductor",
        "TMPDIR": temporary,
        "TEMP": temporary,
        "TMP": temporary,
    }
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Image Classifier Lab locally.")
    parser.add_argument("--headless", action="store_true", help="Do not open a browser.")
    parser.add_argument("--runtime-home", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--release-lock", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hold-lock", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    try:
        with args.hold_lock.open("rb") if args.hold_lock else nullcontext():
            configure_runtime(args.runtime_home)
            if args.check:
                sys.path.insert(0, str(root))
                import_module("main")
                return

            from streamlit.web import cli

            os.environ["IMAGE_CLASSIFIER_LAB_LOCAL_RUN"] = "1"
            cli.main(
                [
                    "run",
                    str(root / "main.py"),
                    "--global.developmentMode=false",
                    "--server.address=127.0.0.1",
                    "--browser.serverAddress=127.0.0.1",
                    f"--server.headless={str(args.headless).lower()}",
                    "--server.showEmailPrompt=false",
                    "--server.fileWatcherType=none",
                    "--browser.gatherUsageStats=false",
                ]
            )
    finally:
        if args.release_lock:
            lock = args.runtime_home.parent / ".operation.lock"
            (lock / str(os.getpid())).unlink()
            lock.rmdir()


if __name__ == "__main__":
    main()
