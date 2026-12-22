"""Versioned local launchers, handed directly to the browser."""

from __future__ import annotations

import html
import inspect
import logging
import os
from urllib.parse import urlsplit

import streamlit as st

from app import __version__

_BUILDS = (
    (
        "MACOS",
        "Mac (Apple Silicon)",
        "Extract the download and open the image-classifier-lab folder. In Terminal, run ./launch.",
    ),
    (
        "WINDOWS",
        "Windows",
        "Extract the download and open the image-classifier-lab folder. "
        "In PowerShell, run powershell -ExecutionPolicy Bypass -File .\\launch.",
    ),
    (
        "LINUX",
        "Linux",
        "Extract the download and open a terminal in the image-classifier-lab folder. "
        "Run ./launch.",
    ),
)
_LOG = logging.getLogger(__name__)
_RELEASE_DOWNLOAD = "https://github.com/jmamodeo/image-classifier-lab/releases/latest/download/"
_PLATFORM_ZIP = {"MACOS": "macos", "WINDOWS": "windows", "LINUX": "linux"}


def _published_url(platform: str) -> str:
    return f"{_RELEASE_DOWNLOAD}image-classifier-lab-{__version__}-{_PLATFORM_ZIP[platform]}.zip"


def _asset_url(platform: str) -> str | None:
    setting = f"IMAGE_CLASSIFIER_LAB_{platform}_DOWNLOAD_URL"
    url = os.environ.get(setting, "").strip() or _published_url(platform)
    try:
        parsed = urlsplit(url)
        local_preview = (
            parsed.scheme == "http"
            and parsed.hostname == "127.0.0.1"
            and st.get_option("server.address") == "127.0.0.1"
        )
        if (
            (parsed.scheme == "https" or local_preview)
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not any(character.isspace() for character in url)
        ):
            return url
    except ValueError:
        pass
    _LOG.error(
        "%s must be an HTTPS release URL, or an HTTP URL on 127.0.0.1 "
        "when the app is bound to 127.0.0.1.",
        setting,
    )
    return None


@st.dialog("Try on your own hardware", width="small")
def _download_dialog() -> None:
    st.write(
        "Choose your platform. The first launch downloads Python and dependencies, "
        "then opens the lab in your browser. To update, download and extract the new package."
    )
    st.write("On Windows and Linux, an NVIDIA GPU is required to use the GPU option.")
    st.caption(
        "To remove the local installation and its caches, close the lab "
        "and run the uninstall command included in the download."
    )
    javascript = "unsafe_allow_javascript" in inspect.signature(st.html).parameters
    options = []
    for platform, label, instructions in _BUILDS:
        url = _asset_url(platform)
        if url is None:
            options.append(f"<li><strong>{label}</strong> — download not published yet.</li>")
            continue
        hidden = ' hidden=""' if javascript else ""
        options.append(
            f'<li><a href="{html.escape(url, quote=True)}" rel="noopener">{label}</a>'
            f'<p aria-live="polite"{hidden}>{html.escape(instructions)} '
            "The file saves wherever your browser puts downloads.</p></li>"
        )
    markup = '<ul id="hardware-download-options">' + "".join(options) + "</ul>"
    if javascript:
        st.html(
            markup
            + """
            <script>
            requestAnimationFrame(() => {
                const options = document.getElementById("hardware-download-options");
                if (!options) return;
                options.onclick = (event) => {
                    const link = event.target.closest("a");
                    if (!link) return;
                    options.querySelectorAll("p").forEach((item) => {
                        item.hidden = item !== link.nextElementSibling;
                    });
                };
            });
            </script>
            """,
            unsafe_allow_javascript=True,
        )
    else:
        st.html(markup)


def render_hardware_download() -> None:
    if os.environ.get("IMAGE_CLASSIFIER_LAB_LOCAL_RUN") == "1":
        return
    with st.container(key="local-download-footer"):
        if st.button("Run locally", key="try-own-hardware", icon=":material/download:"):
            _download_dialog()
