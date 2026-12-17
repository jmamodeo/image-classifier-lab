"""Stage platform ZIPs containing the fixed app archive and its companion commands."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import stat
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
UV_VERSION = "0.13.16"
PYTHON_VERSION = "3.11.18"
PLATFORMS = {
    "macos-arm64": (
        "Darwin:arm64",
        "aarch64-apple-darwin.tar.gz",
        "6705a3fdf9d789910aeb02bcd0b5aa865c62e7a524c5ef997599f263d98ec94c",
        "launch.command",
        "uninstall.command",
    ),
    "windows-x64": (
        "AMD64",
        "x86_64-pc-windows-msvc.zip",
        "340717c4fb84fe07e4ffe8fa44c2108626992f7a0c8607dfe780ff7cb915c351",
        "launch.ps1",
        "uninstall.ps1",
    ),
    "linux-x64": (
        "Linux:x86_64",
        "x86_64-unknown-linux-gnu.tar.gz",
        "26978cb79bfc8ce241cbe9d991003bd83a261c4e585d54c8a02901ee4783f806",
        "launch",
        "uninstall",
    ),
}
SOURCE = (
    ".streamlit/config.toml",
    "LICENSE",
    "LICENSE-CONTENT",
    "image_classifier_lab",
    "main.py",
    "packaging/launcher.py",
    "packaging/pyproject.toml",
    "packaging/uv.lock",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def write_checksum(path: Path) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="ascii"
    )


def zip_file(archive: ZipFile, path: str, data: bytes, mode: int = 0o644) -> None:
    entry = ZipInfo(path)
    entry.create_system = 3
    entry.external_attr = (stat.S_IFREG | mode) << 16
    archive.writestr(entry, data, compress_type=ZIP_DEFLATED)


def preview_source() -> bytes:
    tracked = git("ls-files", "-z", "--", *SOURCE).decode().split("\0")
    # Release runtime files can be untracked while developing the local preview.
    runtime = [name for name in SOURCE if name.startswith("packaging/")]
    source = io.BytesIO()
    with ZipFile(source, "w") as output:
        for path in sorted(set(filter(None, tracked)) | set(runtime)):
            zip_file(output, path, (ROOT / path).read_bytes())
    return source.getvalue()


def stage(output: Path, *, preview: bool = False) -> None:
    commit = git("rev-parse", "HEAD").decode().strip()

    def read(path: str) -> str:
        if preview:
            return (ROOT / path).read_text(encoding="utf-8")
        return git("show", f"{commit}:{path}").decode()

    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError(f"Expected a stable release version, got {version!r}")
    base = f"image-classifier-lab-v{version}"
    output.mkdir(parents=True, exist_ok=True)
    source = preview_source() if preview else git("archive", "--format=zip", commit, *SOURCE)
    source_hash = hashlib.sha256(source).hexdigest()
    release = f"v{version} (local preview of {commit})" if preview else f"v{version} ({commit})"

    for platform, (architecture, uv_asset, uv_hash, launcher, uninstaller) in PLATFORMS.items():
        windows = launcher.endswith(".ps1")
        template = launcher if windows else "launch.sh"
        script = read(f"packaging/{template}")
        values = {
            "ARCHITECTURE": architecture,
            "PYTHON_VERSION": PYTHON_VERSION,
            "UV_URL": f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-{uv_asset}",
            "UV_SHA256": uv_hash,
            "SOURCE_SHA256": source_hash,
            "RELEASE": release,
            "INSTALL_ID": f"v{version}-{source_hash[:12]}",
        }
        path = output / f"{base}-launcher-{platform}.zip"
        with ZipFile(path, "w") as archive:
            zip_file(archive, f"{base}/app.zip", source)
            for name, action in ((launcher, "launch"), (uninstaller, "uninstall")):
                pins = {**values, "ACTION": action}
                rendered = re.sub(
                    r"@([A-Z0-9_]+)@", lambda match, pins=pins: pins[match[1]], script
                )
                zip_file(
                    archive,
                    f"{base}/{name}",
                    rendered.encode("ascii"),
                    0o644 if windows else 0o755,
                )
        write_checksum(path)
        print(f"{path.name}: {path.stat().st_size:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--preview", action="store_true", help="Stage from the working tree.")
    args = parser.parse_args()
    stage(args.output.resolve(), preview=args.preview)


if __name__ == "__main__":
    main()
