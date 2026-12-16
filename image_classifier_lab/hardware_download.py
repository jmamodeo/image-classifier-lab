"""Published standalone builds, handed directly to the browser."""

from __future__ import annotations

import html
import inspect
import logging
import os
from urllib.parse import urlsplit

import streamlit as st

_BUILDS = (
    (
        "MACOS",
        "Apple Silicon Mac",
        "Unzip the download, then open Image Classifier Lab.app.",
    ),
    (
        "WINDOWS",
        "Windows (64-bit)",
        "Extract the ZIP, then double-click Image Classifier Lab.exe in the extracted folder.",
    ),
    (
        "LINUX",
        "Linux (64-bit)",
        "Extract the .tar.gz, then run ./image-classifier-lab from the extracted folder.",
    ),
)
_LOG = logging.getLogger(__name__)


def _asset_url(platform: str) -> str | None:
    setting = f"IMAGE_CLASSIFIER_LAB_{platform}_DOWNLOAD_URL"
    url = os.environ.get(setting, "").strip()
    if not url:
        return None
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme == "https"
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and not any(character.isspace() for character in url)
        ):
            return url
    except ValueError:
        pass
    _LOG.error("%s must be a public HTTPS URL for a release asset.", setting)
    return None


@st.dialog("Try on your own hardware", width="small")
def _download_dialog() -> None:
    st.write("Choose your platform. The app includes Python and runs locally in your browser.")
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
            f'<p aria-live="polite"{hidden}>{instructions} '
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
    if st.button("Try on your own hardware", key="try-own-hardware", icon=":material/download:"):
        _download_dialog()
