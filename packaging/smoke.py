"""Verify that the frozen launcher serves the real Streamlit UI."""

from __future__ import annotations

import argparse
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

_DOWNLOAD_PREFIX = "https://downloads.example.test/"
_ASSETS = {
    "MACOS": ("Apple Silicon Mac", "macos-arm64.zip"),
    "WINDOWS": ("Windows (64-bit)", "windows-x64.zip"),
    "LINUX": ("Linux (64-bit)", "linux-x64.tar.gz"),
}


def _check_downloads(page: Page) -> None:
    page.route(
        f"{_DOWNLOAD_PREFIX}*",
        lambda route: route.fulfill(
            headers={"Content-Disposition": "attachment"}, body="smoke test"
        ),
    )
    page.get_by_role("button", name="Try on your own hardware").click()
    dialog = page.get_by_role("dialog")
    for label, asset in _ASSETS.values():
        link = dialog.get_by_role("link", name=label)
        instructions = link.locator("xpath=following-sibling::p")
        expect(instructions).to_be_hidden()
        with page.expect_download() as downloaded:
            link.click()
        assert downloaded.value.suggested_filename == asset
        expect(instructions).to_be_visible()
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()


def _check_classification(page: Page, device: str) -> None:
    training = page.locator(".st-key-hardware-backward")
    gpu = training.get_by_role("radio", name="GPU", exact=True)
    if device == "gpu":
        expect(gpu).to_be_enabled()
        training.get_by_text("GPU", exact=True).click()
        expect(gpu).to_be_checked()
    elif device == "cpu-only":
        expect(gpu).to_be_disabled()
        expect(training.get_by_role("radio", name="CPU", exact=True)).to_be_checked()

    mode = page.get_by_test_id("stSelectbox").filter(has_text="Learning mode")
    mode.get_by_role("combobox").click()
    page.get_by_role("option", name="From Scratch").click()
    epochs = page.get_by_test_id("stSlider").filter(has_text="Training epochs")
    epochs.get_by_role("slider").press("Home")
    page.get_by_text("Built-in shapes", exact=True).click()
    page.get_by_role("button", name="Train model").click()
    expect(page.get_by_text("Run 1 · From Scratch · 1 epoch", exact=True)).to_be_visible(
        timeout=120_000
    )

    uploader = page.locator(".st-key-testing-images input[type=file]")
    expect(uploader).to_be_enabled()
    with io.BytesIO() as data:
        Image.new("RGB", (32, 32), "white").save(data, format="PNG")
        uploader.set_input_files(
            {"name": "sample.png", "mimeType": "image/png", "buffer": data.getvalue()}
        )
    page.get_by_role("button", name="Test image").click()
    expect(page.get_by_text("Test 1 · sample.png · Training run 1", exact=True)).to_be_visible()
    if sys.platform == "darwin":
        page.get_by_text("8 Hardware", exact=True).click()
        page.get_by_role("button", name="Compare Core ML precision").click()
        expect(page.get_by_text("Measured float32 package:", exact=False)).to_be_visible(
            timeout=120_000
        )
        expect(page.get_by_text("Against float32 PyTorch on 6 validation images:")).to_be_visible()
    expect(page.get_by_test_id("stException")).to_have_count(0)


def main(executable: Path, device: str) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as workdir, tempfile.TemporaryFile() as logs:
        proc = subprocess.Popen(
            [str(executable.resolve()), "--headless"],
            cwd=workdir,
            env={
                **os.environ,
                "STREAMLIT_SERVER_PORT": str(port),
                **{
                    f"IMAGE_CLASSIFIER_LAB_{key}_DOWNLOAD_URL": _DOWNLOAD_PREFIX + asset
                    for key, (_label, asset) in _ASSETS.items()
                },
            },
            stdout=logs,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"Launcher exited with status {proc.returncode}.")
                try:
                    with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as response:
                        if response.read() == b"ok":
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise TimeoutError("The bundled Streamlit server did not start.")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page()
                page.goto(url)
                train_button = page.get_by_role("button", name="Train model")
                expect(train_button).to_be_disabled(timeout=60_000)
                expect(page.get_by_test_id("stException")).to_have_count(0)
                _check_downloads(page)
                _check_classification(page, device)
                browser.close()
        except Exception:
            logs.seek(0)
            print(logs.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", choices=("cpu", "cpu-only", "gpu"), default="cpu")
    args = parser.parse_args()
    main(args.executable, args.device)
