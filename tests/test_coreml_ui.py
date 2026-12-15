"""The export controls for a finished run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from torch import nn

from image_classifier_lab.coreml import Export, Timing, Verification
from image_classifier_lab.examples import make_shape_dataset
from image_classifier_lab.hardware import detect_hardware
from image_classifier_lab.lesson_ui import DONE_KEY, LESSON_PARAM, RUN_LOG_KEY
from image_classifier_lab.measure import make_run_record
from image_classifier_lab.model import LearningMode, count_parameters, create_model
from image_classifier_lab.training import EpochMetrics, TrainResult
from image_classifier_lab.ui import Artifact

ROOT = Path(__file__).resolve().parents[1]


def _artifact(model: nn.Module) -> Artifact:
    trainable, total = count_parameters(model)
    return Artifact(
        model=model,
        class_names=("circle", "square", "triangle"),
        result=TrainResult(
            history=(EpochMetrics(1, 1.0, 0.5, 1.0, 0.5),),
            confusion=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            per_class_accuracy=(1.0, 1.0, 1.0),
            trainable_parameters=trainable,
            total_parameters=total,
        ),
        device="cpu",
        signature=("test-run",),
        summary=(),
        mode=LearningMode.NOVEL,
        train_size=3,
        val_size=3,
        details="Test run",
        val_images=tuple(group.images[0] for group in make_shape_dataset(images_per_class=2)),
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="This checks the non-macOS message")
def test_export_from_finished_run() -> None:
    app = AppTest.from_file(str(ROOT / "main.py"), default_timeout=60)
    app.query_params[LESSON_PARAM] = "hardware"
    app.session_state["artifact"] = _artifact(create_model(3, LearningMode.NOVEL, weights=None))
    app.run()
    assert not app.exception
    next(button for button in app.button if button.label == "Convert to Core ML").click().run()
    assert not app.exception
    assert not app.error
    assert any("Package size (float32)" in item.value for item in app.markdown)
    assert any("Core ML runs on macOS only" in item.value for item in app.info)
    assert len(app.get("download_button")) == 1
    exported = next(iter(app.session_state["coreml_exports"].values()))
    app.run()
    assert not app.exception
    assert next(iter(app.session_state["coreml_exports"].values())) is exported
    app.run()
    assert not app.exception
    assert any("Measured float32 package" in item.value for item in app.markdown)
    assert not app.radio(key="coreml_precision").disabled


def _hardware_app(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    *,
    cuda: bool = False,
    mps: bool = False,
    trained: bool = False,
    coreml_reason: str | None = None,
) -> AppTest:
    options = detect_hardware(
        system=system,
        machine=machine,
        macos_version="14.0",
        cuda_available=lambda: cuda,
        mps_available=lambda: mps,
        coreml_runtime_reason=lambda: coreml_reason,
    )
    monkeypatch.setattr("image_classifier_lab.ui.detect_hardware", lambda: options)
    app = AppTest.from_file(str(ROOT / "main.py"), default_timeout=60)
    app.query_params[LESSON_PARAM] = "hardware"
    if trained:
        app.session_state["artifact"] = _artifact(nn.Identity())
    return app.run()


def _measure_button(app: AppTest):
    return next(item for item in app.button if item.label == "Measure on-device inference")


def test_without_coreml_inference_is_a_device_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "linux", "x86_64")
    assert not app.exception
    assert "Hardware" in [item.value for item in app.sidebar.subheader]
    training = next(item for item in app.sidebar.radio if item.label == "Training")
    assert training.options == ["CPU"] and not training.help
    assert app.sidebar.radio(key="training-gpu-unavailable").disabled
    inference = app.sidebar.radio(key="inference-device")
    assert inference.label == "Inference" and inference.options == ["CPU"]
    unavailable_gpu = app.sidebar.radio(key="inference-gpu-unavailable")
    assert unavailable_gpu.disabled and unavailable_gpu.value is None
    assert not [item for item in app.sidebar.checkbox if (item.key or "").startswith("inference-")]
    precision = app.sidebar.radio(key="coreml_precision")
    assert precision.options == ["float32", "float16"] and precision.value == "float32"
    assert not precision.help and not precision.proto.horizontal


def test_coreml_unavailable_on_mac_uses_device_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "Core ML export requires coremltools. Install the app dependencies."
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, coreml_reason=reason)
    assert not app.exception
    inference = app.sidebar.radio(key="inference-device")
    assert inference.options == ["CPU", "GPU"]
    assert not any(item.key == "inference-gpu-unavailable" for item in app.sidebar.radio)


def test_coreml_checkboxes_start_on_cpu_and_need_cpu_for_neural_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True)
    assert not app.exception
    assert [
        (item.label, item.value)
        for item in app.sidebar.checkbox
        if item.key in {"inference-cpu", "inference-CPU_AND_NE", "inference-mps"}
    ] == [("CPU", True), ("Neural Engine", False), ("GPU", False)]
    assert not app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled


def test_intel_mac_disables_neural_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "x86_64", mps=True)
    assert not app.exception
    assert app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled
    assert not app.sidebar.checkbox(key="inference-mps").disabled


def test_gpu_becoming_unavailable_disables_both_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "linux", "x86_64", cuda=True)
    next(item for item in app.sidebar.radio if item.label == "Training").set_value("cuda")
    app.sidebar.radio(key="inference-device").set_value("cuda").run()

    unavailable = detect_hardware(
        system="linux",
        machine="x86_64",
        cuda_available=lambda: False,
        mps_available=lambda: False,
    )
    monkeypatch.setattr("image_classifier_lab.ui.detect_hardware", lambda: unavailable)
    app.run()

    assert not app.exception
    assert next(item for item in app.sidebar.radio if item.label == "Training").value == "cpu"
    assert app.sidebar.radio(key="inference-device").value == "cpu"
    assert app.sidebar.radio(key="training-gpu-unavailable").disabled
    assert app.sidebar.radio(key="inference-gpu-unavailable").disabled


def test_checked_hardware_runs_as_one_configuration_in_a_running_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)
    calls = []

    def convert(model, names, images, precision):
        calls.append(("convert", precision))
        verification = Verification(0 if precision == "float32" else 0.001, 1.0, len(images))
        return Export(b"zip", 128 if precision == "float32" else 64, precision, verification)

    def measure(export, model, image, *, backends):
        calls.append(("measure", export and export.precision, backends))
        if backends == ("CPU_AND_NE",):
            return (Timing("Core ML CPU_AND_NE", None, "Runtime failure"),)
        return (Timing(backends[0], 1.0),)

    monkeypatch.setattr("image_classifier_lab.ui.export_model", convert)
    monkeypatch.setattr("image_classifier_lab.lesson_ui.benchmark_export", measure)
    assert not app.exception
    _measure_button(app).click().run()
    assert calls == [("measure", None, ("cpu",))]

    app.sidebar.checkbox(key="inference-CPU_AND_NE").check()
    app.sidebar.checkbox(key="inference-mps").check().run()
    assert any(
        "Convert to Core ML in the lab to measure CPU + Neural Engine + GPU" in item.value
        for item in app.info
    )
    assert not any(item.label == "Measure on-device inference" for item in app.button)

    next(item for item in app.button if item.label == "Convert to Core ML").click().run()
    _measure_button(app).click().run()
    app.sidebar.checkbox(key="inference-mps").uncheck().run()
    _measure_button(app).click().run()
    app.sidebar.checkbox(key="inference-cpu").uncheck()
    app.sidebar.checkbox(key="inference-mps").check().run()
    _measure_button(app).click().run()
    assert not app.exception
    assert calls[1:] == [
        ("convert", "float32"),
        ("measure", "float32", ("ALL",)),
        ("measure", "float32", ("CPU_AND_NE",)),
        ("measure", "float32", ("mps",)),
    ]
    table = next(item.value for item in app.table if "Median ms" in item.value)
    assert table["Hardware"].tolist() == [
        "CPU",
        "CPU + Neural Engine + GPU",
        "CPU + Neural Engine",
        "GPU",
    ]
    assert table["Runtime"].tolist() == ["PyTorch", "Core ML ALL", "Core ML CPU_AND_NE", "PyTorch"]
    assert table["Median ms"].tolist() == ["1.000", "1.000", "Unavailable", "1.000"]
    assert table["Error"].tolist() == ["", "", "Runtime failure", ""]

    app.sidebar.checkbox(key="inference-cpu").check().run()
    app.sidebar.checkbox(key="inference-CPU_AND_NE").uncheck().run()
    assert any("Selected: CPU + GPU · Core ML CPU_AND_GPU" in item.value for item in app.markdown)
    app.sidebar.radio(key="coreml_precision").set_value("float16").run()
    next(item for item in app.button if item.label == "Convert to Core ML").click().run()
    _measure_button(app).click().run()
    table = next(item.value for item in app.table if "Median ms" in item.value)
    assert table["Precision"].tolist()[-1] == "float16"
    assert len(table["Hardware"]) == 5
    assert any("Measured float16 package: 64 bytes" in item.value for item in app.markdown)


def test_measurement_failure_and_empty_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)

    def measure(export, model, image, *, backends):
        assert export is None and backends == ("cpu",)
        raise RuntimeError("Timer failed")

    monkeypatch.setattr("image_classifier_lab.lesson_ui.benchmark_export", measure)
    _measure_button(app).click().run()
    assert any("Timer failed" in item.value for item in app.error)
    assert not any("Median ms" in item.value for item in app.table)
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert any("Select inference hardware" in item.value for item in app.info)
    assert not any(item.label == "Measure on-device inference" for item in app.button)


def test_conversion_and_verification_failures_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)

    def convert(model, names, images, precision):
        raise RuntimeError("Conversion failed")

    monkeypatch.setattr("image_classifier_lab.ui.export_model", convert)
    next(item for item in app.button if item.label == "Convert to Core ML").click().run()
    assert any("Conversion failed" in item.value for item in app.error)
    assert not app.get("download_button")
    monkeypatch.setattr(
        "image_classifier_lab.ui.export_model",
        lambda *args: Export(b"zip", 128, "float32", None, "Runtime failed"),
    )
    next(item for item in app.button if item.label == "Convert to Core ML").click().run()
    assert len(app.get("download_button")) == 1
    assert any(e.value == "Could not verify the Core ML model: Runtime failed" for e in app.error)


def test_hardware_exercises_persist_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True)
    assert not app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled
    app.session_state[RUN_LOG_KEY] = (
        make_run_record(
            _artifact(nn.Identity()).result,
            mode="From Scratch",
            learning_rate=0.001,
            batch_size=4,
            epochs=1,
            augment=True,
            device_label="CPU",
            seed=0,
        ),
    )
    app.run()
    assert {"Batch", "Device", "Train s/epoch"} <= set(app.table[-1].value.columns)
    for key in ("hardware-neural-engine", "hardware-all"):
        app.checkbox(key=f"done-{key}").check()
    app.run()
    app.button(key="lesson-previous").click().run()
    app.button(key="lesson-next").click().run()
    assert app.checkbox(key="done-hardware-neural-engine").value
    assert app.checkbox(key="done-hardware-all").value
    assert not app.checkbox(key="done-hardware").value
    assert not app.checkbox(key="done-hardware-precision").value
    app.checkbox(key="done-hardware-all").uncheck().run()
    assert app.session_state[DONE_KEY] == {"hardware-neural-engine"}
    assert any(item.value == "1 of 11 exercises marked done." for item in app.caption)
