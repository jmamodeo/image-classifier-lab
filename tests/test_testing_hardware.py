"""Default Testing hardware and visibility of the Neural Engine checkbox."""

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
    ("machine", "mps", "version", "neural", "expected"),
    [
        ("arm64", True, "14.0", True, "ALL"),
        ("arm64", False, "14.0", True, "CPU_AND_NE"),
        ("x86_64", True, "14.0", False, "CPU_AND_GPU"),
        ("arm64", True, "12.6", False, "CPU_AND_GPU"),
        ("x86_64", False, "14.0", False, "CPU_ONLY"),
    ],
)
def test_coreml_defaults_to_available_devices(
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    mps: bool,
    version: str,
    neural: bool,
    expected: str,
) -> None:
    app = _start(monkeypatch, "darwin", machine, mps=mps, version=version)
    assert app.session_state["selected_backend"] == expected
    assert app.sidebar.checkbox(key="inference-cpu").value
    assert app.sidebar.radio(key="inference-backend").value == "Core ML"
    neural_boxes = [item for item in app.sidebar.checkbox if item.label == "Neural Engine"]
    if machine == "arm64":
        box = neural_boxes[0]
        assert box.value is neural
        assert box.disabled is (not neural)
    else:
        assert not neural_boxes
    gpu = app.sidebar.checkbox(key="inference-mps" if mps else "inference-gpu")
    assert gpu.value is mps
    assert gpu.disabled is (not mps)

    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert app.session_state["selected_backend"] is None
    if machine == "arm64":
        assert app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled
    else:
        assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)

    app.sidebar.checkbox(key="inference-cpu").check().run()
    assert app.session_state["selected_backend"] == expected
    if neural:
        app.sidebar.checkbox(key="inference-CPU_AND_NE").uncheck()
    if mps:
        app.sidebar.checkbox(key="inference-mps").uncheck()
    app.run()
    assert not app.exception
    assert app.session_state["selected_backend"] == "CPU_ONLY"

    # Plain PyTorch hides Neural Engine on every platform.
    app.sidebar.radio(key="inference-backend").set_value("PyTorch").run()
    assert app.session_state["selected_backend"] == "cpu"
    assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)
    if mps:
        app.sidebar.radio(key="inference-device").set_value("mps").run()
        assert app.session_state["selected_backend"] == "mps"
        assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)

    app.sidebar.radio(key="inference-backend").set_value("Core ML").run()
    assert not app.exception
    assert bool([item for item in app.sidebar.checkbox if item.label == "Neural Engine"]) == (
        machine == "arm64"
    )


@pytest.mark.parametrize(
    ("system", "machine", "cuda", "mps", "version", "reason"),
    [
        ("linux", "x86_64", False, False, "14.0", None),
        ("linux", "x86_64", True, False, "14.0", None),
        ("linux", "arm64", False, False, "14.0", None),
        ("win32", "AMD64", True, False, "14.0", None),
        ("darwin", "arm64", False, True, "14.0", "Runtime not loaded."),
        ("darwin", "arm64", False, True, "11.7", None),
    ],
)
def test_without_coreml_defaults_to_cpu_and_hides_neural_engine(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    cuda: bool,
    mps: bool,
    version: str,
    reason: str | None,
) -> None:
    app = _start(
        monkeypatch, system, machine, cuda=cuda, mps=mps, version=version, coreml_reason=reason
    )
    assert app.session_state["selected_backend"] == "cpu"
    radio = app.sidebar.radio(key="inference-device")
    assert radio.value == "cpu"
    assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)
    gpu = "cuda" if cuda else "mps" if mps else None
    if gpu:
        radio.set_value(gpu).run()
        assert not app.exception
        assert app.session_state["selected_backend"] == gpu
        assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)
