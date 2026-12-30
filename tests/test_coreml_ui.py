"""Core ML measurements for a finished run."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from torch import nn

from app.coreml import WARMUP_RUNS, Export, Timing, Verification
from app.examples import make_shape_dataset
from app.explanations import CONCEPTS
from app.hardware import detect_hardware
from app.lesson_ui import DONE_KEY, LESSON_KEY, LESSON_PARAM
from app.measure import make_run_record
from app.model import LearningMode, count_parameters, create_model
from app.training import EpochMetrics, TrainResult
from app.ui import TRAINING_RUNS_KEY, Artifact

ROOT = Path(__file__).resolve().parents[1]


def _artifact(model: nn.Module) -> Artifact:
    trainable, total = count_parameters(model)
    result = TrainResult(
        history=(EpochMetrics(1, 1.0, 0.5, 1.0, 0.5),),
        confusion=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        per_class_accuracy=(1.0, 1.0, 1.0),
        trainable_parameters=trainable,
        total_parameters=total,
    )
    return Artifact(
        model=model,
        class_names=("circle", "square", "triangle"),
        result=result,
        device="cpu",
        mode=LearningMode.NOVEL,
        val_images=tuple(group.images[0] for group in make_shape_dataset(images_per_class=2)),
        run_id=1,
        image_fingerprints=frozenset(),
        record=make_run_record(
            result,
            mode="From Scratch",
            learning_rate=0.001,
            batch_size=4,
            epochs=1,
            augment=True,
            device_label="CPU",
            seed=0,
        ),
    )


def sidebar_and_lesson_reader() -> None:
    """The Hardware sidebar beside the kept lesson reader, which the page no longer shows.

    Lesson 8 holds the Core ML comparison and on-device measurements. The reader is
    kept in the repo for reuse, so these checks drive it directly with the settings
    the sidebar produces, the way the page used to.
    """
    import streamlit as st

    from app import ui
    from app.lesson_ui import LabSnapshot, render_curriculum

    ui._ensure_state()
    settings = ui._sidebar()
    runs = tuple(st.session_state.get(ui.TRAINING_RUNS_KEY, ()))
    trained = runs[0] if runs else None
    render_curriculum(
        LabSnapshot(
            class_count=3,
            source="shapes",
            mode=settings.mode,
            batch_size=settings.batch_size,
            val_percent=settings.val_percent,
            seed=settings.seed,
            device_label=settings.device_label,
            device=settings.device,
            trained=trained,
            inference_backend=settings.inference_backend,
            training_records=tuple(run.record for run in runs),
        )
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="Checks comparison without Core ML runtime")
def test_compare_precision_from_finished_run_without_coreml_runtime() -> None:
    app = AppTest.from_function(sidebar_and_lesson_reader, default_timeout=60)
    app.query_params[LESSON_PARAM] = "hardware"
    app.session_state[TRAINING_RUNS_KEY] = (
        _artifact(create_model(3, LearningMode.NOVEL, weights=None)),
    )
    app.run()
    assert not app.exception
    compare = next(button for button in app.button if button.label == "Compare Core ML precision")
    compare.click().run()
    assert not app.exception
    assert not app.error
    assert any("Measured float32 package" in item.value for item in app.markdown)
    assert not app.get("download_button")
    exported = next(iter(app.session_state["coreml_exports"].values()))
    app.run()
    assert not app.exception
    assert next(iter(app.session_state["coreml_exports"].values())) is exported
    app.run()
    assert not app.exception
    assert any("Measured float32 package" in item.value for item in app.markdown)
    assert not any(item.label == "Precision" for item in app.sidebar.radio)


def _lesson_hardware_app(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    *,
    mps: bool = False,
    trained: bool = False,
) -> AppTest:
    """The Hardware sidebar beside the kept lesson reader (see sidebar_and_lesson_reader)."""
    options = detect_hardware(
        system=system,
        machine=machine,
        macos_version="14.0",
        cuda_available=lambda: False,
        mps_available=lambda: mps,
        coreml_runtime_reason=lambda: None,
    )
    monkeypatch.setattr("app.ui.detect_hardware", lambda: options)
    app = AppTest.from_function(sidebar_and_lesson_reader, default_timeout=60)
    app.query_params[LESSON_PARAM] = "hardware"
    if trained:
        app.session_state[TRAINING_RUNS_KEY] = (_artifact(nn.Identity()),)
    return app.run()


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
    monkeypatch.setattr("app.ui.detect_hardware", lambda: options)
    app = AppTest.from_file(str(ROOT / "main.py"), default_timeout=60)
    app.query_params[LESSON_PARAM] = "hardware"
    if trained:
        app.session_state[TRAINING_RUNS_KEY] = (_artifact(nn.Identity()),)
    return app.run()


def _measure_button(app: AppTest):
    return next(item for item in app.button if item.label == "Measure on-device inference")


def test_without_coreml_testing_is_a_device_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "linux", "x86_64")
    assert not app.exception
    hardware = next(item for item in app.sidebar.subheader if item.value == "Hardware")
    assert not hardware.proto.help
    training = next(item for item in app.sidebar.radio if item.label == "Training")
    assert training.options == ["CPU"]
    assert training.help == CONCEPTS["hardware_training"].summary
    assert app.sidebar.radio(key="training-gpu-unavailable").disabled
    inference = app.sidebar.radio(key="inference-device")
    assert inference.label == "Testing" and inference.options == ["CPU"]
    assert inference.help == CONCEPTS["hardware_testing"].summary
    unavailable_gpu = app.sidebar.radio(key="inference-gpu-unavailable")
    assert unavailable_gpu.disabled and unavailable_gpu.value is None
    assert not [item for item in app.sidebar.checkbox if (item.key or "").startswith("inference-")]
    assert not any(item.label == "Precision" for item in app.sidebar.radio)


def test_coreml_unavailable_on_mac_uses_device_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "Core ML export requires coremltools. Install the app dependencies."
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, coreml_reason=reason)
    assert not app.exception
    inference = app.sidebar.radio(key="inference-device")
    assert inference.options == ["CPU", "GPU"]
    assert not any(item.key == "inference-gpu-unavailable" for item in app.sidebar.radio)


def test_coreml_checkboxes_start_on_cpu_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True)
    assert not app.exception
    testing = next(item for item in app.sidebar.markdown if item.value == "**Testing**")
    assert testing.proto.help == CONCEPTS["hardware_testing"].summary
    boxes = [item for item in app.sidebar.checkbox if item.label in {"CPU", "GPU", "Neural Engine"}]
    assert [(item.label, item.value, item.disabled) for item in boxes] == [
        ("CPU", True, False),
        ("Neural Engine", False, False),
        ("GPU", False, False),
    ]
    assert not any(item.label == "Precision" for item in app.sidebar.radio)


def test_collections_use_the_sidebar_backend_and_keep_prior_run_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _hardware_app(monkeypatch, "linux", "x86_64", trained=True)
    exports = []
    coreml_calls = []
    pytorch_calls = []
    exported = Export(b"zip", 3, "float32", None)

    def export(_model, _labels, _images, precision="float32", *, verify):
        exports.append((precision, verify))
        return exported

    @contextmanager
    def prepare(package, labels, backend):
        assert package is exported and labels == ("circle", "square", "triangle")

        def predict(_image):
            coreml_calls.append(backend)
            return (0.8, 0.1, 0.1)

        yield predict

    def pytorch(_model, batch, device):
        pytorch_calls.append((len(batch), device))
        return [[0.8, 0.1, 0.1]]

    monkeypatch.setattr("app.ui.export_model", export)
    monkeypatch.setattr("app.ui.coreml_predictor", prepare)
    monkeypatch.setattr("app.ui.predict_batch_probabilities", pytorch)
    app.radio(key="testing-source").set_value("fruits").run()
    app.button(key="test_image").click().run()
    assert pytorch_calls == [(1, "cpu")] * (WARMUP_RUNS + 30)

    apple = detect_hardware(
        system="darwin",
        machine="arm64",
        macos_version="14.0",
        cuda_available=lambda: False,
        mps_available=lambda: True,
        coreml_runtime_reason=lambda: None,
    )
    monkeypatch.setattr("app.ui.detect_hardware", lambda: apple)
    app.run()
    app.sidebar.checkbox(key="inference-CPU_AND_NE").check()
    app.sidebar.checkbox(key="inference-mps").check().run()
    app.button(key="test_image").click().run()
    assert not app.exception and not app.error
    assert exports == [("float32", False)]
    assert coreml_calls == ["ALL"] * (WARMUP_RUNS + 30)
    assert pytorch_calls == [(1, "cpu")] * (WARMUP_RUNS + 30)
    history = app.dataframe[1].value
    assert history["Images tested"].tolist() == [30, 30]
    assert history["Testing hardware"].tolist() == ["CPU + GPU + Neural Engine", "CPU"]
    assert history["Testing precision"].tolist() == ["float32", "float32"]
    assert history["Training hardware"].tolist() == ["CPU", "CPU"]
    assert history["Training precision"].tolist() == ["float32", "float32"]
    app.session_state["testing-history-table-2"] = {"selection": {"rows": [1]}}
    app.run()
    assert app.text_input(key="testing-result-predicted-1-0").value == "circle"


def test_intel_mac_uses_pytorch_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "x86_64", mps=True)
    assert not app.exception
    assert app.sidebar.radio(key="inference-device").options == ["CPU", "GPU"]
    assert not any(item.label == "Neural Engine" for item in app.sidebar.checkbox)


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
    monkeypatch.setattr("app.ui.detect_hardware", lambda: unavailable)
    app.run()

    assert not app.exception
    assert next(item for item in app.sidebar.radio if item.label == "Training").value == "cpu"
    assert app.sidebar.radio(key="inference-device").value == "cpu"
    assert app.sidebar.radio(key="training-gpu-unavailable").disabled
    assert app.sidebar.radio(key="inference-gpu-unavailable").disabled


def test_checked_hardware_runs_as_one_configuration_in_a_running_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _lesson_hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)
    calls = []

    def convert(model, names, images, precision="float32"):
        calls.append(("convert", precision))
        verification = Verification(0 if precision == "float32" else 0.001, 1.0, len(images))
        return Export(b"zip", 128 if precision == "float32" else 64, precision, verification)

    def measure(export, model, image, *, backends):
        calls.append(("measure", export and export.precision, backends))
        if backends == ("CPU_AND_NE",):
            return (Timing("Core ML CPU_AND_NE", None, "Runtime failure"),)
        return (Timing(backends[0], 1.0),)

    monkeypatch.setattr("app.lesson_ui.export_model", convert)
    monkeypatch.setattr("app.lesson_ui.benchmark_export", measure)
    assert not app.exception
    app.sidebar.checkbox(key="inference-CPU_AND_NE").check()
    app.sidebar.checkbox(key="inference-mps").check().run()
    _measure_button(app).click().run()
    assert calls == [("convert", "float32"), ("measure", "float32", ("ALL",))]

    app.sidebar.checkbox(key="inference-mps").uncheck().run()
    assert len(calls) == 2
    _measure_button(app).click().run()
    app.sidebar.checkbox(key="inference-CPU_AND_NE").uncheck()
    app.sidebar.checkbox(key="inference-mps").check().run()
    _measure_button(app).click().run()
    app.sidebar.checkbox(key="inference-mps").uncheck().run()
    _measure_button(app).click().run()
    assert not app.exception
    assert calls[2:] == [
        ("measure", "float32", ("CPU_AND_NE",)),
        ("measure", "float32", ("CPU_AND_GPU",)),
        ("measure", "float32", ("CPU_ONLY",)),
    ]
    table = next(item.value for item in app.table if "Median ms" in item.value)
    assert table["Hardware"].tolist() == [
        "CPU + Neural Engine + GPU",
        "CPU + Neural Engine",
        "CPU + GPU",
        "CPU (Core ML)",
    ]
    assert table["Runtime"].tolist() == [
        "Core ML ALL",
        "Core ML CPU_AND_NE",
        "Core ML CPU_AND_GPU",
        "Core ML CPU_ONLY",
    ]
    assert table["Median ms"].tolist() == ["1.000", "Unavailable", "1.000", "1.000"]
    assert table["Error"].tolist() == ["", "Runtime failure", "", ""]

    app.sidebar.checkbox(key="inference-mps").check().run()
    assert any("Selected: CPU + GPU · Core ML CPU_AND_GPU" in item.value for item in app.markdown)
    next(item for item in app.button if item.label == "Compare Core ML precision").click().run()
    _measure_button(app).click().run()
    table = next(item.value for item in app.table if "Median ms" in item.value)
    assert table["Precision"].tolist() == ["float32"] * 4
    assert len(table["Hardware"]) == 4
    assert calls[0] == ("convert", "float32")
    assert sum(call[0] == "convert" for call in calls) == 1
    assert any("Measured float32 package: 128 bytes" in item.value for item in app.markdown)


def test_measurement_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _lesson_hardware_app(monkeypatch, "linux", "x86_64", trained=True)

    def measure(export, model, image, *, backends):
        assert export is None and backends == ("cpu",)
        raise RuntimeError("Timer failed")

    monkeypatch.setattr("app.lesson_ui.benchmark_export", measure)
    _measure_button(app).click().run()
    assert any("Timer failed" in item.value for item in app.error)
    assert not any("Median ms" in item.value for item in app.table)


def test_conversion_and_verification_failures_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _lesson_hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)

    def convert(model, names, images, precision="float32"):
        raise RuntimeError("Conversion failed")

    monkeypatch.setattr("app.lesson_ui.export_model", convert)
    next(item for item in app.button if item.label == "Compare Core ML precision").click().run()
    assert any("Conversion failed" in item.value for item in app.error)
    assert not app.get("download_button")
    monkeypatch.setattr(
        "app.lesson_ui.export_model",
        lambda *args: Export(b"zip", 128, "float32", None, "Runtime failed"),
    )
    next(item for item in app.button if item.label == "Compare Core ML precision").click().run()
    assert not app.get("download_button")
    assert any(e.value == "Could not verify the Core ML model: Runtime failed" for e in app.error)


def test_exploring_hardware_does_not_require_measurements(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _lesson_hardware_app(monkeypatch, "darwin", "arm64", mps=True)
    assert not app.sidebar.checkbox(key="inference-CPU_AND_NE").disabled
    app.session_state[TRAINING_RUNS_KEY] = (_artifact(nn.Identity()),)
    app.run()
    assert any("Train s/epoch" in table.value.columns for table in app.table)
    assert [item.key for item in app.main.checkbox] == ["done-hardware"]
    app.checkbox(key="done-hardware").check().run()
    app.button_group(key=LESSON_KEY).set_value("evaluation").run()
    app.button_group(key=LESSON_KEY).set_value("hardware").run()
    assert app.checkbox(key="done-hardware").value
    assert app.session_state[DONE_KEY] == {"hardware"}
    assert not app.session_state["coreml_exports"]
    assert not app.session_state["inference_timings"]
    assert any(item.value == "1 of 8 lessons explored." for item in app.caption)


def test_empty_hardware_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)
    app.radio(key="testing-source").set_value("fruits").run()
    assert not app.button(key="test_image").disabled
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert not app.exception and not app.error
    assert any(
        item.value == "Select Testing hardware in Settings to test images."
        for item in app.main.info
    )
    assert app.button(key="test_image").disabled
    app.sidebar.checkbox(key="inference-cpu").check().run()
    assert not app.exception and not app.error
    assert not app.button(key="test_image").disabled
    assert not any(
        item.value == "Select Testing hardware in Settings to test images."
        for item in app.main.info
    )


def test_empty_hardware_selection_in_lesson(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _lesson_hardware_app(monkeypatch, "darwin", "arm64", mps=True, trained=True)
    app.sidebar.checkbox(key="inference-cpu").uncheck().run()
    assert not app.exception and not app.error
    assert any(
        item.value == "Select inference hardware in the sidebar to measure it."
        for item in app.main.info
    )
    assert not any(item.label == "Measure on-device inference" for item in app.button)
