"""Stage Mac, Windows, and Linux zips that contain launch and uninstall."""

from __future__ import annotations

import argparse
import stat
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = {
    "macos": ("launch", "uninstall"),
    "windows": ("launch.ps1", "uninstall.ps1"),
    "linux": ("launch", "uninstall"),
}


def zip_file(archive: ZipFile, path: str, data: bytes, mode: int) -> None:
    entry = ZipInfo(path)
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | mode) << 16
    archive.writestr(entry, data, compress_type=ZIP_DEFLATED)


def stage(output: Path) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = project["project"]["version"]
    folder = f"image-classifier-lab-{version}"
    output.mkdir(parents=True, exist_ok=True)
    for platform, (launcher, uninstaller) in PLATFORMS.items():
        path = output / f"{folder}-{platform}.zip"
        windows = platform == "windows"
        mode = 0o644 if windows else 0o755
        with ZipFile(path, "w") as archive:
            launch_bytes = (ROOT / "packaging" / launcher).read_bytes()
            uninstall_bytes = (ROOT / "packaging" / uninstaller).read_bytes()
            zip_file(archive, f"{folder}/launch", launch_bytes, mode)
            zip_file(archive, f"{folder}/uninstall", uninstall_bytes, mode)
        print(path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    stage(args.output.resolve())


if __name__ == "__main__":
    main()
