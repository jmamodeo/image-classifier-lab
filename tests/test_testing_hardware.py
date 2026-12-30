"""Automatically selected Testing backend and its hardware controls."""

from functools import partial

import pytest
from streamlit.testing.v1 import AppTest

from app.hardware import detect_hardware


def testing_sidebar() -> None:
    import streamlit as st

    from app import ui

    ui._ensure_state()
    settings = ui._sidebar()
    st.session_state["selected_backend"] = settings.inference_backend
    st.session_state["selected_precision"] = settings.precision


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
    ("mps", "version", "neural"),
    [
        (True, "14.0", True),
        (False, "14.0", True),
        (True, "12.6", False),
        (False, "12.6", False),
    ],
)
def test_apple_silicon_checkbox_combinations(
    monkeypatch: pytest.MonkeyPatch, mps: bool, version: str, neural: bool
) -> None:
    app = _start(monkeypatch, "darwin", "arm64", mps=mps, version=version)
    assert app.session_state["selected_backend"] == "CPU_ONLY"
    boxes = [item for item in app.sidebar.checkbox if item.label in {"CPU", "GPU", "Neural Engine"}]
    assert [(item.label, item.value, item.disabled) for item in boxes] == [
        ("CPU", True, False),
        ("Neural Engine", False, not neural),
        ("GPU", False, not mps),
    ]
    assert app.sidebar.radio(key="coreml_precision").value == "float32"

    if neural:
        app.sidebar.checkbox(key="inference-CPU_AND_NE").check().run()
        assert app.session_state["selected_backend"] == "CPU_AND_NE"
        app.run()
        assert app.sidebar.checkbox(key="inference-CPU_AND_NE").value
    if mps:
        app.sidebar.checkbox(key="inference-mps").check().run()
        assert app.session_state["selected_backend"] == ("ALL" if neural else "CPU_AND_GPU")

    # Unchecking CPU hides and clears Neural Engine.
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)
    assert app.session_state["selected_backend"] == ("mps" if mps else None)
    assert not any(item.label == "Precision" for item in app.sidebar.radio)
    assert any(
        item.value == "Select CPU or GPU to test images." for item in app.sidebar.caption
    ) == (not mps)

    app.sidebar.checkbox(key="inference-cpu").check().run()
    assert not app.sidebar.checkbox(key="inference-CPU_AND_NE").value
    assert app.session_state["selected_backend"] == ("CPU_AND_GPU" if mps else "CPU_ONLY")
    assert app.sidebar.radio(key="coreml_precision").value == "float32"

    app.sidebar.checkbox(key="inference-cpu").uncheck()
    if mps:
        app.sidebar.checkbox(key="inference-mps").uncheck()
    app.run()
    assert not app.exception
    assert app.session_state["selected_backend"] is None
    assert any(item.value == "Select CPU or GPU to test images." for item in app.sidebar.caption)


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
    assert not any(item.label == "Precision" for item in app.sidebar.radio)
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


@pytest.mark.parametrize("gpu_only", [True, False])
def test_precision_is_remembered_after_switching_away_from_coreml(
    monkeypatch: pytest.MonkeyPatch, gpu_only: bool
) -> None:
    app = _start(monkeypatch, "darwin", "arm64", mps=True)
    assert app.sidebar.radio(key="coreml_precision").value == "float32"
    app.sidebar.radio(key="coreml_precision").set_value("float16").run()
    assert app.session_state["selected_precision"] == "float16"
    app.run()
    assert app.sidebar.radio(key="coreml_precision").value == "float16"

    if gpu_only:
        app.sidebar.checkbox(key="inference-mps").check().run()
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert app.session_state["selected_backend"] == ("mps" if gpu_only else None)
    assert not any(item.label == "Precision" for item in app.sidebar.radio)
    assert app.session_state["selected_precision"] == "float32"

    app.sidebar.checkbox(key="inference-cpu").check().run()
    assert app.session_state["selected_backend"] == ("CPU_AND_GPU" if gpu_only else "CPU_ONLY")
    assert app.sidebar.radio(key="coreml_precision").value == "float16"
    assert app.session_state["selected_precision"] == "float16"

    app.sidebar.radio(key="coreml_precision").set_value("float32").run()
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    app.sidebar.checkbox(key="inference-cpu").check().run()
    assert app.sidebar.radio(key="coreml_precision").value == "float32"
    assert app.session_state["selected_precision"] == "float32"
    assert not app.exception
