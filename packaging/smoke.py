"""Exercise a clean install, offline relaunch, and uninstall with the real Streamlit UI."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import ZipFile

from archive import PLATFORMS, stage
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

_ASSETS = {
    "MACOS": ("Apple Silicon Mac", "macos-arm64", "launch.command"),
    "WINDOWS": ("Windows (64-bit)", "windows-x64", "launch.ps1"),
    "LINUX": ("Linux (64-bit)", "linux-x64", "launch"),
}


def _check_downloads(page: Page, assets: dict[str, Path]) -> None:
    footer = page.locator("#stSidebar .st-key-local-download-footer")
    footer.get_by_role("button", name="Run locally", exact=True).click()
    dialog = page.get_by_role("dialog")
    for key, (label, platform, launcher) in _ASSETS.items():
        link = dialog.get_by_role("link", name=label)
        instructions = link.locator("xpath=following-sibling::p")
        expect(instructions).to_be_hidden()
        with page.expect_download() as downloaded:
            link.click()
        assert downloaded.value.suggested_filename == assets[key].name
        folder = assets[key].name.removesuffix(f"-launcher-{platform}.zip")
        with ZipFile(downloaded.value.path()) as archive:
            launcher_path = f"{folder}/{launcher}"
            uninstaller_path = f"{folder}/{PLATFORMS[platform][4]}"
            app_path = f"{folder}/app.zip"
            assert sorted(archive.namelist()) == [app_path, launcher_path, uninstaller_path]
            if key != "WINDOWS":
                assert archive.getinfo(launcher_path).external_attr >> 16 & 0o111
                assert archive.getinfo(uninstaller_path).external_attr >> 16 & 0o111
            with ZipFile(io.BytesIO(archive.read(app_path))) as app:
                assert {"main.py", "packaging/uv.lock"} <= set(app.namelist())
        expect(instructions).to_be_visible()
        expect(instructions).to_contain_text(launcher)


def _check_classification(page: Page, device: str) -> None:
    mode = page.get_by_test_id("stSelectbox").filter(has_text="Learning mode")
    mode.get_by_role("combobox").click()
    page.get_by_role("option", name="From Scratch").click()
    expect(mode.get_by_role("combobox")).to_have_value("From Scratch")

    training = page.locator(".st-key-hardware-backward")
    gpu = training.get_by_role("radio", name="GPU", exact=True)
    if device == "gpu":
        expect(gpu).to_be_enabled()
        training.get_by_text("GPU", exact=True).click()
        expect(gpu).to_be_checked()
    elif device == "cpu-only":
        expect(gpu).to_be_disabled()
        expect(training.get_by_role("radio", name="CPU", exact=True)).to_be_checked()

    epochs = page.get_by_test_id("stSlider").filter(has_text="Training epochs")
    epochs.get_by_role("slider").press("Home")
    page.locator(".st-key-source").get_by_text("Built-in shapes", exact=True).click()
    page.get_by_role("button", name="Train model").click()
    testing = page.locator(".st-key-testing-images")
    toolbar = page.locator(".st-key-testing-toolbar")
    training_results = page.locator(".st-key-app-results")
    trained = training_results.get_by_test_id("stMetricLabel").get_by_text("Validation accuracy")
    expect(trained).to_be_visible(timeout=120_000)
    toolbar.get_by_text("Built-in shapes", exact=True).click()
    expect(testing.get_by_role("combobox", name="Class Size")).to_be_visible()
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    test_button = page.locator(".st-key-testing-action").get_by_role(
        "button", name="Test images", exact=True
    )
    test_button.click()
    results = page.locator(".st-key-testing-results")
    prediction = results.locator(".st-key-prediction-result")
    filename = prediction.get_by_test_id("stImageCaption")
    expect(filename).to_have_text("circle 1", timeout=120_000)
    history = page.locator(".st-key-testing-history")
    expect(
        history.get_by_role(
            "columnheader", name="Model training run", exact=True, include_hidden=True
        )
    ).to_be_attached()
    testing_time = results.get_by_test_id("stMetric").filter(has_text="Total testing time")
    saved_time = testing_time.get_by_test_id("stMetricValue").inner_text()
    training_history = page.locator(".st-key-training-history")
    selected_run = training_history.locator(
        '[role="row"][aria-selected="true"] [role="gridcell"][aria-colindex="1"]'
    )
    page.get_by_role("button", name="Train model").click()
    expect(selected_run).to_have_text("2", timeout=120_000)
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    history.get_by_role("button", name="View training run 1", exact=True).click()
    expect(selected_run).to_have_text("1")
    page.wait_for_function(
        """() => {
            const heading = document.querySelector('#training-history')?.getBoundingClientRect();
            const header = document.querySelector('[data-testid="stHeader"]');
            return heading
                && heading.top >= header.getBoundingClientRect().bottom
                && heading.bottom <= window.innerHeight;
        }"""
    )
    expect(testing_time.get_by_test_id("stMetricValue")).to_have_text(saved_time)
    expect(results.get_by_test_id("stMetricLabel").get_by_text("Time per image")).to_be_visible()
    expect(results.get_by_text(re.compile(r"^Test \d+ ·"))).to_have_count(0)
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    footers = page.locator(":is(.st-key-app-train, .st-key-testing-action)").evaluate_all(
        """sections => sections.map(section => {
            const style = getComputedStyle(section);
            const right = section.getBoundingClientRect().right - parseFloat(style.paddingRight);
            return [style.borderTop, style.padding, Math.abs(
                section.querySelector('button').getBoundingClientRect().right - right
            )];
        })"""
    )
    assert len(footers) == 2 and footers[0] == footers[1] and footers[0][2] < 1, footers
    assert footers[0][0].startswith("1px solid"), footers
    class_picker = results.get_by_role("combobox", name="Class", exact=True)
    class_picker.evaluate("element => element.scrollIntoView({block: 'center'})")
    class_picker.click()
    page.get_by_role("option", name="square (10)", exact=True).click()
    expect(filename).to_have_text("square 1")
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    result_slider = results.get_by_role("slider", name="Image result")
    result_slider.press("End")
    expect(filename).to_have_text("square 10")
    expect(results.get_by_text(re.compile(r"^Image result:"))).to_have_count(0)
    tiles = page.locator(":is(.st-key-app-results, .st-key-testing-results)").get_by_test_id(
        "stMetric"
    )
    confidence = page.get_by_test_id("stMetricLabel").get_by_text("Confidence", exact=True)
    tiles = tiles.filter(has_not=confidence)
    expect(tiles).to_have_count(8)
    styles = tiles.evaluate_all(
        """async tiles => {
            await document.fonts.ready;
            return tiles.map(tile => {
                const { width, height } = tile.getBoundingClientRect();
                const style = id => getComputedStyle(tile.querySelector(`[data-testid="${id}"] p`));
                const label = style('stMetricLabel');
                const value = style('stMetricValue');
                return [width, height, label.fontSize, value.fontSize, value.fontWeight];
            });
        }"""
    )
    assert all(style == styles[0] for style in styles[1:]), styles
    toolbar.get_by_text("Upload images", exact=True).click()
    uploader = testing.locator(".st-key-test-files-1 input[type=file]")
    expect(uploader).to_be_enabled()
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    with io.BytesIO() as data:
        Image.new("RGB", (32, 24), "white").save(data, format="PNG")
        uploader.set_input_files(
            {"name": "sample.png", "mimeType": "image/png", "buffer": data.getvalue()}
        )
    test_button.click()
    expect(filename.filter(has_text=re.compile(r"^sample\.png$"))).to_be_visible(timeout=120_000)
    page.locator('[data-test-script-state="notRunning"]').wait_for()
    expect(results.get_by_test_id("stMetric").filter(has=confidence)).to_be_visible()
    images, captions, tile, row = prediction.evaluate(
        """async preview => {
            const row = preview.closest('[data-testid="stHorizontalBlock"]');
            const images = [...row.querySelectorAll('img')];
            await Promise.all(images.map(image => image.decode()));
            const captions = [...row.querySelectorAll('[data-testid="stImageCaption"]')];
            return [
                images.map(image => image.getBoundingClientRect().toJSON()),
                captions.map(caption => [caption.innerText, caption.getBoundingClientRect().top]),
                row.querySelector('[data-testid="stMetric"]').getBoundingClientRect().toJSON(),
                row.getBoundingClientRect().toJSON(),
            ];
        }"""
    )
    preview, chart = images
    assert preview["right"] < chart["left"], images
    for dimension in ("top", "width", "height"):
        assert abs(preview[dimension] - chart[dimension]) < 1, images
    (filename, filename_top), (axis_label, axis_label_top) = captions
    assert (filename, axis_label) == ("sample.png", "Softmax share (%)")
    assert abs(filename_top - axis_label_top) < 1, captions
    assert chart["bottom"] < tile["top"], (chart, tile)
    assert abs(chart["left"] - tile["left"]) < 1 and abs(chart["width"] - tile["width"]) < 1
    assert abs(row["bottom"] - tile["bottom"]) < 1, (row, tile)
    toolbar.get_by_text("Built-in shapes", exact=True).click()
    size = testing.get_by_role("combobox", name="Class Size")
    expect(size).to_have_value("Small (3 × 10 images)")
    thumbnails = testing.locator(".st-key-class_card_test_shapes_1 [data-testid='stImage'] img")
    seen = set()
    for label, per_class in (("Small", 10), ("Medium", 50), ("Large", 100)):
        if label != "Small":
            size.evaluate("element => element.scrollIntoView({block: 'center'})")
            size.click()
            page.get_by_role("option", name=f"{label} (3 × {per_class} images)").click()
        count = "10 images" if label == "Small" else f"{per_class} images · showing 10"
        expect(testing.get_by_text(count, exact=True)).to_have_count(3)
        page.locator('[data-test-script-state="notRunning"]').wait_for()
        expect(thumbnails).to_have_count(10)
        shown = set(thumbnails.evaluate_all("images => images.map(image => image.src)"))
        assert len(shown) == 10 and seen.isdisjoint(shown)
        seen.update(shown)
    if sys.platform == "darwin":
        page.get_by_text("8 Hardware", exact=True).click()
        page.get_by_role("button", name="Compare Core ML precision").click()
        expect(page.get_by_text("Measured float32 package:", exact=False)).to_be_visible(
            timeout=120_000
        )
        expect(page.get_by_text("Against float32 PyTorch on 6 validation images:")).to_be_visible()
    expect(page.get_by_test_id("stException")).to_have_count(0)


class _DownloadHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        if self.path.endswith(".zip"):
            self.send_header("Content-Disposition", f'attachment; filename="{self.path[1:]}"')
        super().end_headers()


@contextmanager
def _serve(assets: Path) -> Iterator[str]:
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(_DownloadHandler, directory=assets)
    ) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def _launcher_path(workdir: Path) -> str:
    if sys.platform == "win32":
        return str(Path(os.environ["SYSTEMROOT"]) / "System32")
    tools = workdir / "tools"
    tools.mkdir()
    native_tools = ("shasum", "sw_vers") if sys.platform == "darwin" else ("sha256sum",)
    for name in (
        "cat",
        "curl",
        "dirname",
        "gzip",
        "mkdir",
        "ps",
        "rm",
        "rmdir",
        "tar",
        "uname",
        "unzip",
        *native_tools,
    ):
        command = shutil.which(name)
        if not command:
            raise RuntimeError(f"Launcher prerequisite isn't installed: {name}")
        (tools / name).symlink_to(command)
    return str(tools)


@contextmanager
def _run(command: list[str], workdir: Path, env: dict[str, str]) -> Iterator[str]:
    # Read through a separate handle so the log reader and child don't share an offset.
    log_path = workdir / "launcher.log"
    with log_path.open("wb") as logs:
        proc = subprocess.Popen(
            command,
            cwd=workdir,
            env=env,
            stdout=logs,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"Launcher exited with status {proc.returncode}.")
                match = re.search(rb"http://127\.0\.0\.1:\d+", log_path.read_bytes())
                if match:
                    url = match[0].decode()
                    try:
                        with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1) as response:
                            if response.read() == b"ok":
                                break
                    except (urllib.error.URLError, TimeoutError):
                        pass
                time.sleep(1)
            else:
                raise TimeoutError("The installed Streamlit server did not start.")
            yield url
        except Exception:
            print(log_path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        check=True,
                        capture_output=True,
                    )
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main(platform: str, device: str) -> None:
    with tempfile.TemporaryDirectory(prefix="lab-launcher-") as directory:
        workdir = Path(directory)
        assets_dir = workdir / "assets"
        assets_dir.mkdir()
        installed = workdir / "user data"
        with _serve(assets_dir) as base:
            stage(assets_dir, preview=True)
            assets = {
                key: next(assets_dir.glob(f"*-launcher-{target}.zip"))
                for key, (_, target, _) in _ASSETS.items()
            }
            download = next(
                path for path in assets.values() if path.name.endswith(f"{platform}.zip")
            )
            extracted = workdir / "extracted"
            extracted.mkdir()
            bundle = extracted / download.name.removesuffix(f"-launcher-{platform}.zip")
            launcher = bundle / PLATFORMS[platform][3]
            uninstaller = bundle / PLATFORMS[platform][4]
            if sys.platform == "win32":
                with ZipFile(download) as archive:
                    archive.extractall(extracted)
                powershell = shutil.which("powershell.exe")
                if not powershell:
                    raise RuntimeError("The Windows PowerShell launcher couldn't be found.")
                command = [powershell, "-NoProfile", "-File", str(launcher), "-Headless"]
                uninstall = [powershell, "-NoProfile", "-File", str(uninstaller)]
                confirm = "-Yes"
            else:
                subprocess.run(["unzip", "-q", str(download), "-d", str(extracted)], check=True)
                command = [str(launcher), "--headless"]
                uninstall = [str(uninstaller)]
                confirm = "--yes"
            remove = [*uninstall, confirm]

            env = {
                **os.environ,
                "IMAGE_CLASSIFIER_LAB_LOCAL_HOME": str(installed),
                "PATH": _launcher_path(workdir),
                **{
                    f"IMAGE_CLASSIFIER_LAB_{key}_DOWNLOAD_URL": f"{base}/{path.name}"
                    for key, path in assets.items()
                },
            }
            env.pop("IMAGE_CLASSIFIER_LAB_LOCAL_RUN", None)
            env.pop("STREAMLIT_SERVER_PORT", None)
            export = workdir / "saved-export"
            export.mkdir()
            protected = export / "keep.txt"
            protected.write_text("exported by the user")
            unrelated = export / "installs"
            unrelated.mkdir()
            refused = subprocess.run(
                remove,
                cwd=workdir,
                env={**env, "IMAGE_CLASSIFIER_LAB_LOCAL_HOME": str(export)},
                capture_output=True,
                timeout=30,
                text=True,
            )
            assert refused.returncode != 0 and "Cannot verify" in refused.stderr, refused
            assert set(export.iterdir()) == {protected, unrelated}

            source = bundle / "app.zip"
            original = source.read_bytes()
            try:
                source.unlink()
                for payload, error in (
                    (None, "app.zip is missing"),
                    (b"not the expected app archive", "Checksum mismatch"),
                ):
                    if payload is not None:
                        source.write_bytes(payload)
                    failed = subprocess.run(
                        command, cwd=workdir, env=env, capture_output=True, timeout=60, text=True
                    )
                    assert failed.returncode != 0 and error in failed.stderr, failed
                    assert not list(installed.glob("installs/*/ready"))
            finally:
                source.write_bytes(original)

            with socket.socket() as first_port:
                first_port.bind(("127.0.0.1", 0))
                initial = {**env, "STREAMLIT_SERVER_PORT": str(first_port.getsockname()[1])}
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                with _run(command, workdir, initial) as url:
                    busy = subprocess.run(
                        remove, cwd=workdir, env=env, capture_output=True, timeout=30, text=True
                    )
                    assert busy.returncode != 0 and "The lab may be running" in busy.stderr, busy
                    page = browser.new_page()
                    page.goto(url)
                    expect(page.get_by_role("button", name="Train model")).to_be_disabled(
                        timeout=60_000
                    )
                    expect(page).to_have_title("Image Classifier Lab")
                    run_locally = page.get_by_role("button", name="Run locally", exact=True)
                    expect(run_locally).to_have_count(0)
                    page.close()
                    page = browser.new_page(viewport={"width": 1280, "height": 1200})
                    page.goto(url)
                    _check_classification(page, device)
                    page.close()

                ready = next(installed.glob("installs/*/ready"))
                assert ready.read_text().strip() == hashlib.sha256(original).hexdigest()
                installed_at = ready.stat().st_mtime_ns
                source.unlink()
                offline = {
                    **env,
                    "HTTPS_PROXY": "http://127.0.0.1:1",
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "NO_PROXY": "127.0.0.1",
                }
                with socket.socket() as occupied:
                    if sys.platform != "win32":
                        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        occupied.bind(("127.0.0.1", 8501))
                        occupied.listen(1)
                    except OSError:
                        # The default port may already be occupied on a developer machine.
                        try:
                            with socket.create_connection(("127.0.0.1", 8501), timeout=1):
                                pass
                        except OSError:
                            raise
                    with _run(command, workdir, offline) as url:
                        assert not url.endswith(":8501")
                        page = browser.new_page()
                        page.goto(url)
                        expect(page.get_by_role("button", name="Train model")).to_be_disabled(
                            timeout=60_000
                        )
                        expect(page.get_by_test_id("stException")).to_have_count(0)
                assert ready.stat().st_mtime_ns == installed_at

                python = (
                    ready.parent
                    / "venv"
                    / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
                )
                hosted = [
                    str(python),
                    "-m",
                    "streamlit",
                    "run",
                    str(ready.parent / "source" / "main.py"),
                    "--server.address=127.0.0.1",
                    "--server.headless=true",
                    "--server.showEmailPrompt=false",
                    "--browser.gatherUsageStats=false",
                ]
                with _run(
                    hosted,
                    workdir,
                    {**offline, "MPLCONFIGDIR": str(installed / "runtime/cache/matplotlib")},
                ) as url:
                    page = browser.new_page()
                    page.goto(url)
                    _check_downloads(page, assets)
                    page.close()
                browser.close()

            source.write_bytes(original)
            declined = subprocess.run(
                uninstall,
                cwd=workdir,
                env=offline,
                input="n\n",
                capture_output=True,
                check=True,
                timeout=30,
                text=True,
            )
            assert "Cancelled." in declined.stdout and ready.is_file(), declined

            old = installed / "installs" / "v0.0.0-old"
            old.mkdir()
            (old / "old-version").touch()
            linked = installed / "runtime" / "outside"
            if sys.platform == "win32":
                subprocess.run(
                    [
                        powershell,
                        "-NoProfile",
                        "-Command",
                        "New-Item -ItemType Junction -Path $env:LAB_TEST_LINK "
                        "-Target $env:LAB_TEST_TARGET | Out-Null",
                    ],
                    env={**offline, "LAB_TEST_LINK": str(linked), "LAB_TEST_TARGET": str(export)},
                    check=True,
                    timeout=30,
                )
            else:
                linked.symlink_to(export, target_is_directory=True)
            for _ in range(2):
                subprocess.run(remove, cwd=workdir, env=offline, check=True, timeout=120)
                assert not installed.exists()
                assert protected.read_text() == "exported by the user"
                assert unrelated.is_dir()
                assert launcher.is_file() and uninstaller.is_file() and source.is_file()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=PLATFORMS)
    parser.add_argument("--device", choices=("cpu", "cpu-only", "gpu"), default="cpu")
    args = parser.parse_args()
    main(args.platform, args.device)
