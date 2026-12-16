"""Archive the native build and record its digest for release."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    dist = Path("dist").resolve()
    artifacts = Path("artifacts").resolve()
    artifacts.mkdir(exist_ok=True)
    asset = f"image-classifier-lab-v{version('image-classifier-lab')}"
    if sys.platform == "darwin":
        archive = artifacts / f"{asset}-macos-arm64.zip"
        subprocess.run(
            [
                "ditto",
                "-c",
                "-k",
                "--keepParent",
                str(dist / "Image Classifier Lab.app"),
                str(archive),
            ],
            check=True,
        )
    else:
        name, archive_format = (
            ("windows-x64", "zip") if sys.platform == "win32" else ("linux-x64", "gztar")
        )
        archive = Path(
            shutil.make_archive(
                str(artifacts / f"{asset}-{name}"),
                archive_format,
                root_dir=dist,
                base_dir="image-classifier-lab",
            )
        )
    with archive.open("rb") as download:
        digest = hashlib.file_digest(download, "sha256").hexdigest()
    archive.with_name(f"{archive.name}.sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii"
    )
    print(f"{archive.name}: {archive.stat().st_size:,} bytes")
    if archive.stat().st_size >= 2 * 1024**3:
        print("This archive exceeds the GitHub Releases per-file limit; use the approved host.")


if __name__ == "__main__":
    main()
