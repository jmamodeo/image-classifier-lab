"""Start the bundled lab on the user's own computer."""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path


def main() -> None:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Run Image Classifier Lab locally.")
    parser.add_argument("--headless", action="store_true", help="Do not open a browser.")
    args = parser.parse_args()

    from streamlit.web import cli

    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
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


if __name__ == "__main__":
    main()
