"""Automatically selected Testing backend and its hardware controls."""

from functools import partial

import pytest
from streamlit.testing.v1 import AppTest

from app.hardware import detect_hardware


def testing_sidebar() -> None:
    import streamlit as st

    from app import ui

    ui._ensure_state()
    st.session_state["selected_backend"] = ui._sidebar().inference_backend


def _start(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    *,
    cuda: bool = False,
    mps: bool = False,
    version: str = "14.0",
    coreml_reason: str | None = None,
) -> AppTest:
    monkeypatch.setattr(
        "app.ui.detect_hardware",
        partial(
            detect_hardware,
            system=system,
            machine=machine,
            macos_version=version,
            cuda_available=lambda: cuda,
            mps_available=lambda: mps,
            coreml_runtime_reason=lambda: coreml_reason,
        ),
    )
    app = AppTest.from_function(testing_sidebar, default_timeout=60).run()
    assert not app.exception
    return app


@pytest.mark.parametrize(
    ("mps", "version", "neural", "expected"),
    [
        (True, "14.0", True, "ALL"),
        (False, "14.0", True, "CPU_AND_NE"),
        (True, "12.6", False, "CPU_AND_GPU"),
        (False, "12.6", False, "CPU_ONLY"),
    ],
)
def test_apple_silicon_defaults_to_coreml_with_available_devices(
    monkeypatch: pytest.MonkeyPatch, mps: bool, version: str, neural: bool, expected: str
) -> None:
    app = _start(monkeypatch, "darwin", "arm64", mps=mps, version=version)
    assert app.session_state["selected_backend"] == expected
    boxes = [item for item in app.sidebar.checkbox if item.label in {"CPU", "GPU", "Neural Engine"}]
    assert [(item.label, item.value, item.disabled) for item in boxes] == [
        ("CPU", True, True),
        ("GPU", mps, not mps),
        ("Neural Engine", neural, not neural),
    ]
    assert "inference-device" not in [item.key for item in app.sidebar.radio]

    if neural:
        app.sidebar.checkbox(key="inference-CPU_AND_NE").uncheck().run()
        assert app.session_state["selected_backend"] == ("CPU_AND_GPU" if mps else "CPU_ONLY")
    if mps:
        app.sidebar.checkbox(key="inference-mps").uncheck().run()
    assert not app.exception
    assert app.session_state["selected_backend"] == "CPU_ONLY"


@pytest.mark.parametrize(
    ("system", "machine", "cuda", "mps", "version", "reason", "gpu"),
    [
        ("darwin", "arm64", False, True, "14.0", "Core ML export requires coremltools.", "mps"),
        ("darwin", "arm64", False, False, "14.0", "Runtime not loaded.", None),
        ("darwin", "arm64", False, True, "11.7", None, "mps"),
        ("darwin", "x86_64", False, True, "14.0", None, "mps"),
        ("linux", "x86_64", False, False, "14.0", None, None),
        ("linux", "x86_64", True, False, "14.0", None, "cuda"),
        ("linux", "arm64", False, False, "14.0", None, None),
        ("win32", "AMD64", True, False, "14.0", None, "cuda"),
    ],
)
def test_pytorch_testing_matches_training_choice(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    cuda: bool,
    mps: bool,
    version: str,
    reason: str | None,
    gpu: str | None,
) -> None:
    app = _start(
        monkeypatch, system, machine, cuda=cuda, mps=mps, version=version, coreml_reason=reason
    )
    training = next(item for item in app.sidebar.radio if item.label == "Training")
    testing = app.sidebar.radio(key="inference-device")
    assert testing.options == training.options == (["CPU", "GPU"] if gpu else ["CPU"])
    assert testing.value == "cpu"
    assert app.session_state["selected_backend"] == "cpu"
    assert not any(item.label in {"CPU", "GPU", "Neural Engine"} for item in app.sidebar.checkbox)
    if gpu:
        testing.set_value(gpu).run()
        assert not app.exception
        assert app.session_state["selected_backend"] == gpu
        assert next(item for item in app.sidebar.radio if item.label == "Training").value == "cpu"
    else:
        assert app.sidebar.radio(key="inference-gpu-unavailable").disabled
        assert app.sidebar.radio(key="training-gpu-unavailable").disabled


@pytest.mark.parametrize("missing", ["convert", "trace"])
def test_coreml_detection_falls_back_when_conversion_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    import torch

    from app import coreml

    ct = SimpleNamespace(convert=None if missing == "convert" else lambda: None)
    monkeypatch.setattr(coreml, "_coremltools", lambda: ct)
    model = ModuleType("coremltools.models.model")
    model._MLModelProxy = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "coremltools.models.model", model)
    if missing == "trace":
        monkeypatch.delattr(torch.jit, "trace")
    assert coreml._coreml_runtime_reason() == (
        "Core ML conversion is unavailable with the installed libraries."
    )
