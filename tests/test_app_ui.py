"""The lab page, driven through Streamlit's AppTest the way a browser would."""

from __future__ import annotations

import io
import json
import re
import urllib.error
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import examples, hardware_download, ui
from app.coreml import Export
from app.data import LabeledImages
from app.errors import TrainingError
from app.lesson_ui import LabSnapshot
from app.model import LearningMode
from app.observations import RunTrace

APP_PATH = str(Path(__file__).resolve().parent.parent / "main.py")
TIMEOUT = 180
IMAGES_PER_CLASS = 4


def new_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)


def by_label(widgets: Sequence[Any], label: str) -> Any:
    return next(widget for widget in widgets if widget.label == label)


def train_button(app: AppTest) -> Any:
    return by_label(app.button, "Train model")


def png(color: tuple[int, int, int] = (200, 40, 40), size: int = 48) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


def images(app: AppTest) -> list[Any]:
    """Every image element on the page. Matplotlib figures arrive as images."""
    return [element for element in app.main if type(element).__name__ == "Image"]


def texts(elements: Sequence[Any]) -> list[str]:
    return [str(element.value) for element in elements]


def configure_tiny_run(app: AppTest, mode: LearningMode = LearningMode.NOVEL) -> AppTest:
    """Smallest run the controls allow: one epoch, batch of two, CPU, seed 0."""
    app.radio(key="source").set_value("fruits")
    by_label(app.sidebar.radio, "Training").set_value("cpu")
    by_label(app.sidebar.selectbox, "Learning mode").set_value(mode)
    by_label(app.sidebar.number_input, "Batch size").set_value(2)
    by_label(app.sidebar.slider, "Training epochs").set_value(1)
    by_label(app.sidebar.slider, "Validation split (%)").set_value(50)
    by_label(app.sidebar.number_input, "Random seed").set_value(0)
    return app


@pytest.fixture
def small_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    original = ui._cached_fruit_image_groups
    monkeypatch.setattr(
        ui,
        "_cached_fruit_image_groups",
        lambda *, testing=False: (
            original(testing=True) if testing else examples.make_fruit_dataset(IMAGES_PER_CLASS)
        ),
    )


@pytest.fixture(scope="module")
def trained_app() -> Iterator[AppTest]:
    """One real tiny training run, shared by the tests that read its results."""
    with pytest.MonkeyPatch.context() as patch:
        original = ui._cached_fruit_image_groups
        patch.setattr(
            ui,
            "_cached_fruit_image_groups",
            lambda *, testing=False: (
                original(testing=True) if testing else examples.make_fruit_dataset(IMAGES_PER_CLASS)
            ),
        )
        app = new_app().run()
        configure_tiny_run(app).run()
        train_button(app).click().run()
    yield app


def test_app_loads_on_simple_images() -> None:
    app = new_app().run()
    assert not app.exception
    assert app.title[0].value == "Welcome to Image Classifier Lab"
    assert app.radio(key="source").value == "fruits"
    assert app.radio(key="testing-source").value == "fruits"
    assert not train_button(app).disabled
    assert not any('class="ic-app-footer"' in text for text in texts(app.markdown))
    assert not any("ic-statusbar" in text or "ic-chip" in text for text in texts(app.markdown))
    assert app.main.caption[0].value == ui.VIDEO_LESSON_PLACEHOLDER
    mode = by_label(app.sidebar.selectbox, "Learning mode")
    assert mode.options == ["Pretrained", "From Scratch"]
    assert mode.proto.filter_mode == 3  # FILTER_MODE_NONE: a plain dropdown, no typing


def test_training_options_keep_help_and_remain_editable() -> None:
    app = new_app().run()
    shuffle = by_label(app.sidebar.checkbox, "Shuffle training images")
    augment = by_label(app.sidebar.checkbox, "Augment training images")
    assert shuffle.help and augment.help
    shuffle.uncheck()
    augment.uncheck().run()
    assert not app.exception
    assert not by_label(app.sidebar.checkbox, "Shuffle training images").value
    assert not by_label(app.sidebar.checkbox, "Augment training images").value
    assert by_label(app.sidebar.number_input, "Batch size").help
    assert by_label(app.sidebar.slider, "Training epochs").help
    assert by_label(app.sidebar.number_input, "Random seed").help


def test_source_options_include_public_labeled_images(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = [
        LabeledImages(
            "airplane", tuple(Image.new("RGB", (32, 32), (200, 40, 40)) for _ in range(24))
        ),
        LabeledImages(
            "automobile", tuple(Image.new("RGB", (32, 32), (20, 40, 200)) for _ in range(24))
        ),
        LabeledImages("bird", tuple(Image.new("RGB", (32, 32), (20, 200, 40)) for _ in range(24))),
    ]
    monkeypatch.setattr(ui, "_scene_image_groups", lambda: groups)
    app = new_app().run()
    assert app.radio(key="source").options == [
        "Simple images",
        "Complex images",
        "Upload your own",
    ]
    app.radio(key="source").set_value("scenes").run()
    assert not app.exception
    assert not train_button(app).disabled
    assert not any("Public CIFAR-10 images" in text for text in texts(app.caption))
    labels = [field for field in app.text_input if field.label == "Label assigned"]
    assert [field.value for field in labels] == ["airplane", "automobile", "bird"]
    assert all(field.disabled for field in labels)
    assert texts(app.caption).count("10 images") == 6


def test_builtin_class_sizes_are_independent_and_survive_switching_sources() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload")
    app.radio(key="testing-source").set_value("upload").run()
    assert not any(item.label == "Class Size" for item in app.selectbox)
    app.radio(key="source").set_value("fruits")
    app.radio(key="testing-source").set_value("fruits").run()
    training = app.selectbox(key="training-class-size")
    testing = app.selectbox(key="testing-class-size")
    assert training.value == testing.value == "Small"
    assert (
        training.options
        == testing.options
        == [
            "Small (3 × 10 images)",
            "Medium (3 × 50 images)",
            "Large (3 × 100 images)",
        ]
    )
    training.set_value("Medium")
    testing.set_value("Large").run()
    captions = texts(app.caption)
    assert captions.count("50 images · showing 10") == 3
    assert captions.count("100 images · showing 10") == 3

    app.radio(key="testing-source").set_value("upload").run()
    assert [item.key for item in app.selectbox if item.label == "Class Size"] == [
        "training-class-size"
    ]
    app.radio(key="testing-source").set_value("fruits").run()
    assert app.selectbox(key="training-class-size").value == "Medium"
    assert app.selectbox(key="testing-class-size").value == "Large"
    assert ui.TESTING_RUNS_KEY not in app.session_state


def test_built_in_shapes_fill_the_same_class_cards(small_examples: None) -> None:
    app = new_app().run()
    app.radio(key="source").set_value("fruits").run()
    assert not app.exception
    labels = [field for field in app.text_input if field.label == "Label assigned"]
    assert [field.value for field in labels] == ["apple", "orange", "banana"]
    assert all(field.disabled for field in labels)
    assert texts(app.caption).count(f"{IMAGES_PER_CLASS} images") == 3
    assert "**Class 3**" in texts(app.markdown)
    assert not any("Simple on purpose" in text for text in texts(app.caption))
    assert not any("held out to score the run" in text for text in texts(app.caption))
    assert not train_button(app).disabled


def lesson_reader(lab) -> None:
    # AppTest runs this function on its own, without this module's imports.
    from app.lesson_ui import render_curriculum

    render_curriculum(lab)


def lesson_snapshot(**changes: Any) -> LabSnapshot:
    lab = LabSnapshot(
        class_count=3,
        source="shapes",
        mode=LearningMode.TRANSFER,
        batch_size=4,
        val_percent=20,
        seed=0,
        device_label="CPU",
        device="cpu",
        trained=None,
        inference_backend="cpu",
    )
    return replace(lab, **changes)


def test_first_lesson_reads_pixels_from_the_visible_training_drawings_without_a_run() -> None:
    # The lesson reader is kept in the repo but no longer shown on the page.
    groups = examples.make_shape_dataset(max(examples.BUILTIN_CLASS_SIZES.values()))
    medium = examples.BUILTIN_CLASS_SIZES["Medium"]
    shapes = tuple(
        examples.LabeledImages(group.label, tuple(group.images[:medium])) for group in groups
    )
    app = AppTest.from_function(
        lesson_reader, args=(lesson_snapshot(shapes=shapes),), default_timeout=TIMEOUT
    ).run()
    app.radio(key="pixel-shape").set_value("square")
    app.multiselect(key="pixel-rgb").set_value(["Blue"]).run()
    last_square = groups[1].images[medium - 1]
    values = set()
    for index in (1, 64):
        app.slider(key="pixel-index").set_value(index).run()
        assert not app.exception
        description = next(text for text in texts(app.caption) if text.startswith("Last square"))
        assert "Showing Blue." in description
        row, col, red, green, blue = map(int, re.findall(r"\d+", description))
        assert (red, green, blue) == last_square.getpixel((col - 1, row - 1))
        values.add((red, green, blue))
    assert len(values) == 2
    assert ui.TRAINING_RUNS_KEY not in app.session_state
    assert ui.TESTING_RUNS_KEY not in app.session_state


def test_sidebar_starts_with_settings_and_main_sections_remain_in_order() -> None:
    app = new_app().run()
    assert [header.value for header in app.sidebar.header] == ["Settings"]
    assert app.sidebar.children[0] == app.sidebar.header[0]
    assert not any(
        'aria-label="Outline"' in getattr(getattr(item, "proto", None), "body", "")
        for item in app.sidebar
    )
    headings = list(app.main.subheader)
    assert [(heading.value, heading.proto.anchor) for heading in headings] == [
        ("Training", "training"),
        ("Testing", "testing"),
    ]


def test_lessons_are_replaced_by_a_subtle_video_placeholder() -> None:
    app = new_app().run()
    assert not app.exception
    elements = list(app.main)
    welcome = next(item for item in app.title if item.value == ui.WELCOME_TITLE)
    placeholder = next(item for item in app.caption if item.value == ui.VIDEO_LESSON_PLACEHOLDER)
    assert ui.VIDEO_LESSON_PLACEHOLDER == "Video lesson coming soon"
    training = next(item for item in app.subheader if item.value == "Training")
    assert elements.index(welcome) < elements.index(placeholder) < elements.index(training)
    # The welcome subtitle is gone; only the placeholder sits between the heading and Training.
    between = elements[elements.index(welcome) + 1 : elements.index(training)]
    assert [item.value for item in between if item in app.caption] == [ui.VIDEO_LESSON_PLACEHOLDER]
    assert not any(
        "Learn how vision" in text or "lesson text" in text
        for text in texts(app.main.caption) + texts(app.main.markdown)
    )
    # Nothing from the lesson reader is on the page.
    assert not any(item.value == "Lessons" for item in app.subheader)
    assert not any(item.key == "lesson" for item in app.button_group)
    assert not app.get("progress")
    assert not any(item.value.startswith("#### ") for item in app.markdown)
    assert not any("lessons explored" in text for text in texts(app.caption))
    assert not any((item.key or "").startswith("done-") for item in app.checkbox)


def test_hardware_download_dialog_links_only_published_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://downloads.example.test/image-classifier-lab-launcher-macos-arm64.zip"
    monkeypatch.setenv("IMAGE_CLASSIFIER_LAB_MACOS_DOWNLOAD_URL", url)
    monkeypatch.setenv("IMAGE_CLASSIFIER_LAB_WINDOWS_DOWNLOAD_URL", "javascript:void(0)")
    monkeypatch.delenv("IMAGE_CLASSIFIER_LAB_LINUX_DOWNLOAD_URL", raising=False)
    app = new_app().run()
    button = app.sidebar.button(key="try-own-hardware")
    assert button.label == "Run locally"
    assert list(app.sidebar)[-1] == button
    assert all(item.key != button.key for item in app.main.button)
    button.click().run()

    assert not app.exception
    content = next(
        item.proto.body
        for item in app.get("html")
        if 'id="hardware-download-options"' in item.proto.body
    )
    options = ElementTree.fromstring(content.split("</ul>", 1)[0] + "</ul>")
    linux = (
        "https://github.com/jmamodeo/image-classifier-lab/releases/latest/download/"
        "image-classifier-lab-1.1.1-linux.zip"
    )
    assert [(link.text, link.attrib["href"]) for link in options.findall("./li/a")] == [
        ("Mac (Apple Silicon)", url),
        ("Linux", linux),
    ]
    instructions = "".join(options.itertext())
    assert "image-classifier-lab folder" in instructions
    assert "run ./launch" in instructions
    assert any("uninstall command included in the download" in text for text in texts(app.caption))
    assert any(
        "On Windows and Linux, an NVIDIA GPU is required to use the GPU option." in text
        for text in texts(app.markdown)
    )
    assert "Windows — download not published yet." in "".join(options.itertext())


def test_local_runtime_hides_download_even_with_a_published_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGE_CLASSIFIER_LAB_LOCAL_RUN", "1")
    monkeypatch.setenv(
        "IMAGE_CLASSIFIER_LAB_MACOS_DOWNLOAD_URL",
        "https://downloads.example.test/image-classifier-lab-launcher-macos-arm64.zip",
    )
    app = new_app().run()
    assert not app.exception
    assert all(button.key != "try-own-hardware" for button in app.button)


@pytest.mark.parametrize(
    ("address", "host", "allowed"),
    [
        ("127.0.0.1", "127.0.0.1", True),
        ("0.0.0.0", "127.0.0.1", False),
        ("127.0.0.1", "downloads.example.test", False),
    ],
)
def test_http_downloads_require_a_loopback_preview(
    monkeypatch: pytest.MonkeyPatch, address: str, host: str, allowed: bool
) -> None:
    url = f"http://{host}:8506/image-classifier-lab-macos-arm64.zip"
    monkeypatch.setenv("IMAGE_CLASSIFIER_LAB_MACOS_DOWNLOAD_URL", url)
    monkeypatch.setattr(hardware_download.st, "get_option", lambda _: address)

    assert hardware_download._asset_url("MACOS") == (url if allowed else None)


def test_training_and_testing_cards_are_below_the_video_placeholder() -> None:
    app = new_app().run()
    assert not app.exception
    elements = list(app.main)
    headings = [
        next(item for item in app.subheader if item.value == title)
        for title in ("Training", "Testing")
    ]
    lab_heading, testing_heading = headings
    for heading in headings:
        assert elements[elements.index(heading) + 1] not in app.caption
    assert not app.main.header
    placeholder = next(item for item in app.caption if item.value == ui.VIDEO_LESSON_PLACEHOLDER)
    assert elements.index(placeholder) < elements.index(lab_heading)
    assert train_button(app) in elements[elements.index(lab_heading) :]
    assert elements.index(train_button(app)) < elements.index(testing_heading)
    card_headings = [
        item.proto.body for item in app.get("html") if item.proto.body.startswith("<h4")
    ]
    assert card_headings == [
        f'<h4 id="{card}-{heading.lower()}">{heading}</h4>'
        for card in ("training", "testing")
        for heading in ("Images", "Model", "History", "Results")
    ]
    assert by_label(app.button, "Test model").disabled
    assert not app.dataframe


def test_upload_defaults_to_three_classes_without_removed_panels(small_examples: None) -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload")
    app.radio(key="testing-source").set_value("upload").run()
    assert not any(text.startswith("Your own images:") for text in texts(app.caption))
    assert sum(item.label == "Label assigned" for item in app.text_input) == 3
    assert sum(item.label == "Images" for item in app.file_uploader) == 3
    assert app.file_uploader(key="test-files-1").disabled
    assert "**Class 3**" in texts(app.markdown)
    assert not any("ic-mode-tile" in text for text in texts(app.sidebar.markdown))
    app.radio(key="source").set_value("fruits").run()
    assert "**Augmentation and the holdout**" not in texts(app.markdown)
    assert not app.exception


def test_training_renders_the_results(trained_app: AppTest) -> None:
    app = trained_app
    assert not app.exception
    assert not any(text.startswith("Using training run") for text in texts(app.caption))
    assert not any("Convert to Core ML" in item.label for item in app.button)
    assert not app.get("download_button")
    assert not app.error
    assert not app.warning
    tiles = {"Validation accuracy", "Validation loss", "Training accuracy", "Total training time"}
    assert tiles <= {metric.label for metric in app.metric}

    names = ["apple", "orange", "banana"]
    class_table = next(t.value for t in app.table if "Accuracy" in t.value.columns)
    assert list(class_table["Class"]) == names
    assert class_table["Validation images"].sum() > 0

    (history,) = app.dataframe
    run_table = history.value
    assert history.proto.column_order == [
        "Run",
        "Validation accuracy",
        "Total training time",
        "Training hardware",
        "Training precision",
        "Learning mode",
        "Training image source",
        "Training class size",
        "Images before split",
        "Learning rate",
        "Batch size",
        "Epochs",
        "Validation split (%)",
        "Shuffle training images",
        "Augment training images",
        "Random seed",
    ]
    assert json.loads(history.proto.selection_default)["selection"]["rows"] == [0]
    (run,) = app.session_state[ui.TRAINING_RUNS_KEY]
    accuracy = f"{run.record.final_val_accuracy:.1%}"
    seconds = sum(epoch.train_seconds + epoch.val_seconds for epoch in run.result.history)
    assert by_label(app.metric, "Validation accuracy").value == accuracy
    assert by_label(app.metric, "Total training time").value == f"{seconds:.2f} s"
    assert list(run_table["Validation accuracy"]) == [accuracy]
    assert list(run_table["Total training time"]) == [f"{seconds:.2f} s"]
    assert list(run_table["Learning mode"]) == ["From Scratch"]
    assert list(run_table["Epochs"]) == [1]
    assert list(run_table["Batch size"]) == [2]
    assert list(run_table["Training hardware"]) == ["CPU"]
    assert list(run_table["Training precision"]) == ["float32"]
    assert list(run_table["Training image source"]) == ["Simple images"]
    assert list(run_table["Training class size"]) == ["Small"]
    assert list(run_table["Images before split"]) == [3 * IMAGES_PER_CLASS]
    assert list(run_table["Validation split (%)"]) == [50]

    assert not any(text.startswith("Measured on CPU") for text in texts(app.caption))
    assert {"Training curves", "Confusion matrix", "Per-class accuracy"} <= {
        tab.label for tab in app.tabs
    }


def test_training_adds_loss_and_confusion_figures(
    trained_app: AppTest,
    small_examples: None,
) -> None:
    fresh = new_app().run()
    configure_tiny_run(fresh).run()
    # The loss and accuracy figure, and the confusion matrix.
    assert len(images(trained_app)) - len(images(fresh)) == 2


def test_lifetime_follows_newest_runs_not_selected_model_settings_or_tests(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lesson reader is kept in the repo but no longer shown on the page, so the
    # Lesson 6 comparison is driven through the reader with the runs the lab recorded.
    (trained,) = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    # The hidden Lesson 5 color check only appears for a run trained on the shapes.
    first = replace(trained, inputs=replace(trained.inputs, source="shapes"))
    epoch = first.result.history[0]
    second = replace(
        first,
        run_id=2,
        inputs=ui.TrainingInputs("scenes", "Large", 300, 20, False),
        device="mps",
        result=replace(
            first.result,
            history=(
                replace(epoch, val_accuracy=0.5, train_seconds=0.5, val_seconds=0.25),
                replace(epoch, epoch=2, val_accuracy=0.8, train_seconds=1.0, val_seconds=0.25),
            ),
        ),
    )

    def reader(*runs: Any) -> AppTest:
        inputs = getattr(runs[0], "inputs", None)
        lab = lesson_snapshot(
            trained=runs[0],
            trained_source=inputs.source if inputs else None,
            latest_runs=tuple(RunTrace(run.run_id, run.mode, run.result.history) for run in runs),
        )
        app = AppTest.from_function(lesson_reader, args=(lab,), default_timeout=TIMEOUT)
        app.query_params["lesson"] = "transfer"
        return app.run()

    def comparison(app: AppTest):
        assert not app.exception and not app.warning
        return next(table.value for table in app.table if "Pass" in table.value.columns)

    app = reader(second, first)
    pair = comparison(app)
    assert list(pair) == ["Pass", "Run 2 · From Scratch", "Run 1 · From Scratch"]
    assert pair["Run 2 · From Scratch"].tolist() == ["0.75 s · 50.0%", "2.00 s · 80.0%"]
    assert pair["Run 1 · From Scratch"].tolist()[1] == "—"

    # Selecting the older model in Training History doesn't change the pair.
    lab = new_app()
    lab.session_state[ui.TRAINING_RUNS_KEY] = (second, first)
    lab.run()
    lab.session_state["training-history-table-2"] = {"selection": {"rows": [1]}}
    lab.run()
    runs = lab.session_state[ui.TRAINING_RUNS_KEY]
    assert comparison(reader(*runs[:2])).equals(pair)

    # Lesson 3 describes the model selected in Training History, here the older Run 1.
    selected = reader(first, second, first)
    selected.button_group(key="lesson").set_value("convolutions").run()
    assert any("Run 1 (From Scratch)" in text for text in texts(selected.caption))
    selected.button_group(key="lesson").set_value("dynamics").run()
    assert selected.radio(key="recolor").value == "circle"
    # Moving between lessons and back leaves the newest-two comparison unchanged.
    selected.button_group(key="lesson").set_value("transfer").run()
    assert comparison(reader(second, first)).equals(pair)

    # A new training run becomes the newest of the pair.
    monkeypatch.setattr(ui, "train_classifier", lambda *_a, **_kw: (first.model, first.result))
    lab.radio(key="source").set_value("fruits").run()
    train_button(lab).click().run()
    runs = lab.session_state[ui.TRAINING_RUNS_KEY]
    assert [run.run_id for run in runs] == [3, 2, 1]
    newest = comparison(reader(*runs[:2]))
    assert list(newest) == ["Pass", "Run 3 · Pretrained", "Run 2 · From Scratch"]
    assert newest["Run 2 · From Scratch"].equals(pair["Run 2 · From Scratch"])


def test_testing_requires_a_click_and_keeps_saved_results(trained_app: AppTest) -> None:
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    app.run()
    app.radio(key="testing-source").set_value("upload").run()
    field = app.text_input(key="test-label-1")
    assert field.label == "Class expected" and field.value == "" and not field.disabled
    app.file_uploader(key="test-files-1").set_value(("probe.png", png(), "image/png")).run()
    assert not app.button(key="test_image").disabled
    assert not any(metric.label == "Confidence" for metric in app.metric)
    app.button(key="test_image").click().run()
    assert not app.exception
    assert not app.error
    names = ("apple", "orange", "banana")
    predicted = app.text_input(key="testing-result-predicted-1-0")
    assert predicted.label == "Class predicted" and predicted.disabled and predicted.value in names
    assert by_label(app.metric, "Confidence").value.endswith("%")
    app.file_uploader(key="test-files-1").set_value(None).run()
    assert "Test 1 · Upload images · 1 image · Training run 1" not in texts(app.caption)
    assert app.text_input(key="testing-result-predicted-1-0").value == predicted.value
    assert app.dataframe[1].value["Test accuracy"].tolist() == ["—"]
    assert app.dataframe[1].value["Images scored"].tolist() == [0]
    assert by_label(app.metric, "Test accuracy").value == "—"
    assert any("without accuracy" in item.value for item in app.caption)
    assert list(app.dataframe[1].value["Run"]) == [1]


def test_testing_evaluates_multiple_upload_sets_with_optional_labels(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    rows = iter([[0.8, 0.1, 0.1]] * (ui.WARMUP_RUNS + 1) + [[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])
    monkeypatch.setattr(
        ui,
        "predict_batch_probabilities",
        lambda *_args: [next(rows)],
    )
    monkeypatch.setattr(
        ui, "perf_counter", iter([10.0, 11.0, 11.1, 11.3, 11.4, 11.6, 11.7, 12.5]).__next__
    )
    app.run()
    app.radio(key="testing-source").set_value("upload").run()
    app.button(key="add-test-set").click().run()
    app.text_input(key="test-label-1").set_value("  APPLE ")
    app.file_uploader(key="test-files-1").set_value(
        [("front.png", png(), "image/png"), ("side.png", png(), "image/png")]
    )
    app.file_uploader(key="test-files-2").set_value(("unlabeled.png", png(), "image/png")).run()
    assert ui.TESTING_RUNS_KEY not in app.session_state
    app.button(key="test_image").click().run()
    assert not app.exception and not app.error
    assert app.dataframe[1].proto.column_order == [
        "Run",
        "Test accuracy",
        "Total testing time",
        "Testing hardware",
        "Testing precision",
        "Model training run",
        "Time per image",
        "Testing image source",
        "Testing class size",
        "Images tested",
        "Images scored",
        "Learning mode",
        "Learning rate",
        "Batch size",
        "Epochs",
        "Validation split (%)",
        "Shuffle training images",
        "Augment training images",
        "Random seed",
        "Training hardware",
        "Training precision",
        "Training image source",
        "Training class size",
        "Images before split",
    ]
    assert app.dataframe[1].value["Images tested"].tolist() == [3]
    assert app.dataframe[1].value["Images scored"].tolist() == [2]
    assert by_label(app.metric, "Test accuracy").value == "100.0%"
    assert by_label(app.metric, "Average confidence").value == "63.3%"
    assert by_label(app.metric, "Confidence").value == "80.0%"
    assert by_label(app.metric, "Time per image").value == "100.00 ms"
    assert not any(text.startswith("Time per image:") for text in texts(app.caption))
    assert "2 correct out of 2 labeled images." not in texts(app.caption)
    expected = app.text_input(key="testing-result-expected-1-0")
    assert (expected.label, expected.value, expected.disabled) == ("Class expected", "APPLE", True)
    class_picker = app.selectbox(key="testing-result-class-1")
    assert class_picker.options == ["APPLE (2)", "Unlabeled"]
    slider = app.slider(key="testing-result-slider-1-0")
    assert (slider.min, slider.max, slider.value) == (1, 2, 1)
    slider.set_value(2).run()
    assert by_label(app.metric, "Confidence").value == "60.0%"
    assert not any(text.startswith("Image result:") for text in texts(app.caption))
    app.selectbox(key="testing-result-class-1").set_value("").run()
    assert not any(field.label == "Image result" for field in app.slider)
    assert not any(
        (field.key or "").startswith("testing-result-expected-") for field in app.text_input
    )
    assert app.text_input(key="testing-result-predicted-1-2").value == "banana"
    assert by_label(app.metric, "Confidence").value == "50.0%"
    app.button(key="remove_test_1").click().run()
    assert app.file_uploader(key="test-files-2").label == "Images for Set 1"
    assert app.dataframe[1].value["Images tested"].tolist() == [3]
    assert by_label(app.metric, "Total testing time").value == "2.50 s"
    assert app.dataframe[1].value["Time per image"].tolist() == ["100.00 ms"]


def test_testing_runs_a_mismatched_collection_without_changing_training_source(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    photos = [
        replace(group, label=label)
        for group, label in zip(
            examples.make_fruit_test_candidates(10), examples.PUBLIC_LABELS, strict=True
        )
    ]
    calls = []

    def public_examples(*, testing: bool) -> list[LabeledImages]:
        assert testing
        return photos

    def predict(_model, batch, _device):
        calls.append(len(batch))
        return [[0.8, 0.1, 0.1] for _ in batch]

    monkeypatch.setattr(ui, "_scene_image_groups", public_examples)
    monkeypatch.setattr(ui, "predict_batch_probabilities", predict)
    app.run()
    assert app.radio(key="testing-source").options == app.radio(key="source").options
    app.radio(key="testing-source").set_value("scenes").run()
    assert app.radio(key="source").value == "fruits"
    fields = [field for field in app.text_input if field.label == "Class expected"]
    assert [field.value for field in fields] == ["airplane", "automobile", "bird"]
    assert all(field.disabled for field in fields)
    assert not calls and not app.button(key="test_image").disabled
    app.button(key="test_image").click().run()
    assert not app.exception
    assert calls == [1] * (30 + ui.WARMUP_RUNS)
    assert app.dataframe[1].value["Testing image source"].tolist() == ["Complex images"]
    assert app.dataframe[1].value["Testing class size"].tolist() == ["Small"]
    assert by_label(app.metric, "Test accuracy").value == "0.0%"
    assert not any(text.startswith("This model cannot predict:") for text in texts(app.caption))
    app.selectbox(key="testing-result-class-1").set_value("automobile").run()
    slider = app.slider(key="testing-result-slider-1-10")
    assert (slider.min, slider.max, slider.value) == (1, 10, 1)
    assert app.text_input(key="testing-result-expected-1-10").value == "automobile"
    app.radio(key="testing-source").set_value("fruits").run()
    fields = [app.text_input(key=f"test-label-fruits-{index}") for index in range(1, 4)]
    assert [field.value for field in fields] == ["apple", "orange", "banana"]
    assert all(field.disabled for field in fields)
    assert app.dataframe[1].value["Testing image source"].tolist() == ["Complex images"]
    assert len(calls) == 30 + ui.WARMUP_RUNS


def test_testing_requires_full_classes_after_duplicate_exclusion(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    (artifact,) = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    groups = examples.make_fruit_test_candidates(50)
    excluded = frozenset(ui.image_fingerprint(image) for image in groups[0].images[:20])
    monkeypatch.setattr(ui, "_cached_fruit_image_groups", lambda *, testing=False: groups)
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = (replace(artifact, image_fingerprints=excluded),)
    app.run()
    app.radio(key="testing-source").set_value("fruits").run()
    assert not app.button(key="test_image").disabled
    app.selectbox(key="testing-class-size").set_value("Medium").run()
    assert app.button(key="test_image").disabled
    assert any("46 of 50 unseen examples" in text for text in texts(app.caption))
    assert any("Choose a smaller size" in text for text in texts(app.warning))


def test_testing_reports_a_failed_builtin_image_download(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*, testing: bool) -> list[LabeledImages]:
        assert testing
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(ui, "_cached_scene_image_groups", fail)
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    app.run()
    app.radio(key="testing-source").set_value("scenes").run()
    assert not app.exception
    assert app.button(key="test_image").disabled
    assert any(
        "Could not download the public CIFAR-10 dataset" in error for error in texts(app.error)
    )


def test_testing_saves_a_bounded_preview_for_a_large_upload(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui, "predict_batch_probabilities", lambda *_args: [[0.8, 0.1, 0.1]])
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    app.run()
    app.radio(key="testing-source").set_value("upload").run()
    photo = io.BytesIO()
    Image.new("RGB", (800, 400)).save(photo, format="PNG")
    app.file_uploader(key="test-files-1").set_value(
        ("wide.png", photo.getvalue(), "image/png")
    ).run()
    app.button(key="test_image").click().run()
    assert not app.exception and not app.error
    (run,) = app.session_state[ui.TESTING_RUNS_KEY]
    (prediction,) = run.predictions
    with Image.open(io.BytesIO(prediction.preview)) as preview:
        assert preview.size == (240, 120)


def test_histories_select_new_runs_and_restore_older_results(
    trained_app: AppTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (first,) = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    pretrained = replace(
        first,
        device="mps",
        mode=LearningMode.TRANSFER,
        record=replace(first.record, mode=LearningMode.TRANSFER.title),
    )
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = tuple(
        replace(first, run_id=number) for number in range(8, 1, -1)
    ) + (pretrained,)
    configure_tiny_run(app.run()).run()
    prediction_models = []

    def predict(model, *_args):
        prediction_models.append(model)
        first_run = len(prediction_models) <= ui.WARMUP_RUNS + 1
        return [[0.8, 0.1, 0.1]] if first_run else [[0.1, 0.8, 0.1]]

    monkeypatch.setattr(ui, "predict_batch_probabilities", predict)
    monkeypatch.setattr(
        ui, "train_classifier", lambda *_args, **_kwargs: (first.model, first.result)
    )
    app.session_state["coreml_exports"] = dict.fromkeys(
        ((1, "float32"), (8, "float32")), Export(b"zip", 3, "float32", None, None)
    )

    app.session_state["training-history-table-8"] = {"selection": {"rows": [7]}}
    app.run()
    app.radio(key="testing-source").set_value("upload").run()
    app.file_uploader(key="test-files-1").set_value(("probe.png", png(), "image/png")).run()
    app.button(key="test_image").click().run()
    assert app.text_input(key="testing-result-predicted-1-0").value == "apple"
    assert app.dataframe[1].value["Learning mode"].tolist() == ["Pretrained"]
    (first_test,) = app.session_state[ui.TESTING_RUNS_KEY]
    app.session_state[ui.TESTING_RUNS_KEY] = (replace(first_test, model_training=None),)
    app.run()
    assert app.dataframe[1].value["Learning mode"].tolist() == ["Pretrained"]
    assert app.dataframe[1].value["Validation split (%)"].tolist() == [50]
    app.session_state[ui.TESTING_RUNS_KEY] = (first_test,)

    app.session_state["training-history-table-8"] = {"selection": {"rows": [0]}}
    app.run()
    app.button(key="view-model-training-run").click().run()
    assert json.loads(app.dataframe[0].proto.selection_default)["selection"]["rows"] == [7]
    assert len(prediction_models) == ui.WARMUP_RUNS + 1

    by_label(app.sidebar.number_input, "Random seed").set_value(19)
    by_label(app.sidebar.slider, "Validation split (%)").set_value(25)
    by_label(app.sidebar.checkbox, "Shuffle training images").uncheck()
    train_button(app).click().run()
    assert not app.exception
    assert list(app.dataframe[0].value["Run"]) == list(range(9, 1, -1))
    assert not app.get("download_button")
    assert (1, "float32") not in app.session_state["coreml_exports"]
    assert (8, "float32") in app.session_state["coreml_exports"]
    assert app.text_input(key="testing-result-predicted-1-0").value == "apple"
    assert app.dataframe[1].value["Learning mode"].tolist() == ["Pretrained"]
    assert len(prediction_models) == ui.WARMUP_RUNS + 1

    app.button(key="test_image").click().run()
    assert app.text_input(key="testing-result-predicted-2-0").value == "orange"
    testing_history = app.dataframe[1].value
    assert testing_history["Model training run"].tolist() == [9, 1]
    assert testing_history["Learning mode"].tolist() == ["From Scratch", "Pretrained"]
    assert testing_history["Training hardware"].tolist() == ["CPU", "GPU"]
    assert testing_history["Training image source"].tolist() == ["Simple images"] * 2
    assert testing_history["Training class size"].tolist() == ["Small"] * 2
    assert testing_history["Random seed"].tolist() == [19, 0]
    assert testing_history["Validation split (%)"].tolist() == [25, 50]
    assert testing_history["Shuffle training images"].tolist() == ["Off", "On"]
    app.session_state["testing-history-table-2"] = {"selection": {"rows": [1]}}
    app.run()
    assert app.text_input(key="testing-result-predicted-1-0").value == "apple"
    assert "Training run 1 is no longer in Training History." in texts(app.caption)
    assert not any(button.key == "view-model-training-run" for button in app.button)
    assert len(prediction_models) == 2 * (ui.WARMUP_RUNS + 1)

    _, oldest_test = app.session_state[ui.TESTING_RUNS_KEY]
    app.session_state[ui.TESTING_RUNS_KEY] = tuple(
        replace(oldest_test, run_id=number) for number in range(8, 0, -1)
    )
    app.run()
    app.button(key="test_image").click().run()
    assert list(app.dataframe[1].value["Run"]) == list(range(9, 1, -1))
    assert app.text_input(key="testing-result-predicted-9-0").value == "orange"
    assert not new_app().run().dataframe


def test_prediction_reports_an_unreadable_upload(trained_app: AppTest) -> None:
    trained_app.radio(key="testing-source").set_value("upload").run()
    uploader = trained_app.file_uploader(key="test-files-1")
    uploader.set_value(("broken.png", b"not an image", "image/png")).run()
    assert not trained_app.exception
    assert trained_app.button(key="test_image").disabled
    assert any("broken.png" in message for message in texts(trained_app.error))
    assert ui.TESTING_RUNS_KEY not in trained_app.session_state
    trained_app.file_uploader(key="test-files-1").set_value(None).run()


def test_testing_does_not_save_a_partial_run_when_a_late_image_is_unreadable(
    trained_app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = new_app()
    app.session_state[ui.TRAINING_RUNS_KEY] = trained_app.session_state[ui.TRAINING_RUNS_KEY]
    monkeypatch.setattr(
        ui,
        "predict_batch_probabilities",
        lambda _model, batch, _device: [[0.8, 0.1, 0.1] for _ in batch],
    )
    app.run()
    app.radio(key="testing-source").set_value("upload").run()
    uploads = [(f"{index}.png", png(), "image/png") for index in range(ui.THUMBNAIL_LIMIT)]
    uploads.append(("broken-late.png", b"not an image", "image/png"))
    app.file_uploader(key="test-files-1").set_value(uploads).run()
    app.button(key="test_image").click().run()
    assert any("broken-late.png" in message for message in texts(app.error))
    assert ui.TESTING_RUNS_KEY not in app.session_state


def test_prediction_reports_a_model_failure(
    trained_app: AppTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> list[list[float]]:
        raise RuntimeError("boom")

    monkeypatch.setattr(ui, "predict_batch_probabilities", fail)
    trained_app.radio(key="testing-source").set_value("upload").run()
    trained_app.file_uploader(key="test-files-1").set_value(("a.png", png(), "image/png")).run()
    trained_app.button(key="test_image").click().run()
    assert any("Could not test images on CPU" in message for message in texts(trained_app.error))
    trained_app.file_uploader(key="test-files-1").set_value(None).run()


def test_prediction_reports_a_class_mismatch(
    trained_app: AppTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ui, "predict_batch_probabilities", lambda *_args: [[0.5, 0.5]])
    trained_app.radio(key="testing-source").set_value("upload").run()
    trained_app.file_uploader(key="test-files-1").set_value(("a.png", png(), "image/png")).run()
    trained_app.button(key="test_image").click().run()
    assert any("does not match these classes" in message for message in texts(trained_app.error))
    trained_app.file_uploader(key="test-files-1").set_value(None).run()


def test_saved_results_need_no_warning_after_settings_change(trained_app: AppTest) -> None:
    accuracy = by_label(trained_app.metric, "Validation accuracy").value
    seed = by_label(trained_app.sidebar.number_input, "Random seed")
    seed.set_value(7).run()
    assert not trained_app.warning
    assert by_label(trained_app.metric, "Validation accuracy").value == accuracy
    by_label(trained_app.sidebar.number_input, "Random seed").set_value(0).run()


def test_upload_form_previews_images_and_enables_training() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    app.text_input(key="label_1").set_value("red")
    app.text_input(key="label_2").set_value("blue")
    app.text_input(key="label_3").set_value("green")
    app.file_uploader(key="files_3").set_value(
        [("g1.png", png((30, 200, 30)), "image/png"), ("g2.png", png((20, 210, 20)), "image/png")]
    )
    app.file_uploader(key="files_1").set_value(
        [("r1.png", png((200, 30, 30)), "image/png"), ("r2.png", png((210, 20, 20)), "image/png")]
    )
    app.file_uploader(key="files_2").set_value([("b1.png", png((30, 30, 200)), "image/png")])
    app.run()
    assert not app.exception
    assert "1 image" in texts(app.caption)
    assert "2 images" in texts(app.caption)
    assert any("Each class needs at least 2" in message for message in texts(app.error))
    assert train_button(app).disabled

    app.file_uploader(key="files_2").set_value(
        [("b1.png", png((30, 30, 200)), "image/png"), ("b2.png", png((20, 20, 210)), "image/png")]
    ).run()
    assert not app.error
    assert not train_button(app).disabled
    assert "**Augmentation and the holdout**" not in texts(app.markdown)


def test_upload_form_without_augmentation_enables_training() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    by_label(app.sidebar.checkbox, "Augment training images").set_value(False)
    app.text_input(key="label_1").set_value("red")
    app.text_input(key="label_2").set_value("blue")
    app.text_input(key="label_3").set_value("green")
    pair = [("1.png", png(), "image/png"), ("2.png", png((10, 10, 220)), "image/png")]
    app.file_uploader(key="files_1").set_value(pair)
    app.file_uploader(key="files_2").set_value(pair).run()
    app.file_uploader(key="files_3").set_value(pair).run()
    assert not app.exception
    assert not train_button(app).disabled
    assert "**Augmentation and the holdout**" not in texts(app.markdown)


def test_upload_form_rejects_an_unreadable_file() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    app.file_uploader(key="files_1").set_value([("bad.png", b"nope", "image/png")]).run()
    assert not app.exception
    assert any("bad.png" in message for message in texts(app.error))
    assert "**Class 2**" in texts(app.markdown)
    assert train_button(app).disabled


def test_upload_form_adds_and_removes_classes() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()

    def training_remove_keys() -> list[str]:
        return [
            button.key
            for button in app.button
            if button.key in {"remove_1", "remove_2", "remove_3", "remove_4"}
        ]

    assert training_remove_keys() == ["remove_1", "remove_2", "remove_3"]
    by_label(app.button, "Add class").click().run()
    assert not app.exception
    assert training_remove_keys() == ["remove_1", "remove_2", "remove_3", "remove_4"]
    app.button(key="remove_4").click().run()
    assert training_remove_keys() == ["remove_1", "remove_2", "remove_3"]
    app.button(key="remove_3").click().run()
    assert not training_remove_keys()


def test_upload_form_stops_adding_at_the_class_limit() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    app.session_state["class_ids"] = list(range(1, 8))
    app.session_state["next_class_id"] = 8
    app.run()
    by_label(app.button, "Add class").click().run()
    assert by_label(app.button, "Add class").disabled
    assert sum(item.label == "Label assigned" for item in app.text_input) == 8


def test_a_single_class_cannot_be_split() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    app.text_input(key="label_1").set_value("only")
    app.file_uploader(key="files_1").set_value(
        [("1.png", png(), "image/png"), ("2.png", png(), "image/png")]
    ).run()
    assert not app.exception
    assert app.error
    assert train_button(app).disabled


def test_batching_problem_is_shown_and_blocks_training(
    small_examples: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise TrainingError("Batch size must be at least 2.")

    monkeypatch.setattr(ui, "resolve_batching", refuse)
    app = new_app().run()
    configure_tiny_run(app).run()
    assert not app.exception
    assert "Batch size must be at least 2." in texts(app.error)
    assert train_button(app).disabled


def _train_with(
    monkeypatch: pytest.MonkeyPatch,
    failure: Callable[[], BaseException],
    mode: LearningMode,
) -> AppTest:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise failure()

    monkeypatch.setattr(ui, "train_classifier", fail)
    app = new_app().run()
    configure_tiny_run(app, mode).run()
    train_button(app).click().run()
    return app


def test_training_error_from_the_library_is_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _train_with(monkeypatch, lambda: TrainingError("No usable batches."), LearningMode.NOVEL)
    assert not app.exception
    assert texts(app.error) == ["No usable batches."]


def test_transfer_download_failure_points_to_novel_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _train_with(
        monkeypatch,
        lambda: urllib.error.URLError("unreachable"),
        LearningMode.TRANSFER,
    )
    assert not app.exception
    assert texts(app.error) == [ui._DOWNLOAD_MESSAGE]


def test_unrelated_runtime_errors_are_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _train_with(monkeypatch, lambda: RuntimeError("shape mismatch"), LearningMode.TRANSFER)
    assert [str(item.value) for item in app.exception] == ["shape mismatch"]


def test_novel_mode_never_reports_a_download_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _train_with(monkeypatch, lambda: ConnectionError("down"), LearningMode.NOVEL)
    assert [str(item.value) for item in app.exception] == ["down"]


def test_is_download_error_reads_the_message() -> None:
    assert ui._is_download_error(urllib.error.URLError("x"))
    assert ui._is_download_error(RuntimeError("HTTP Error 503"))
    assert ui._is_download_error(OSError("certificate verify failed"))
    assert not ui._is_download_error(RuntimeError("size mismatch"))


def test_unstarted_form_is_detected() -> None:
    assert ui._is_unstarted([LabeledImages("", ()), LabeledImages("", ())])
    assert not ui._is_unstarted([LabeledImages("a", ()), LabeledImages("", ())])


def diagrams(app: AppTest) -> dict[str, str]:
    """The network diagrams on the page, keyed by "training-network" or "testing-network"."""
    found = {}
    for item in app.markdown:
        body = str(item.value)
        match = re.search(r'data-diagram="([^"]+)"', body)
        if match and "ic-network-diagram" in body:
            found[match.group(1)] = body
    return found


def diagram_texts(svg: str) -> list[str]:
    root = ElementTree.fromstring(svg[svg.index("<svg") : svg.index("</svg>") + 6])
    shown = []
    for element in root.iter("{http://www.w3.org/2000/svg}text"):
        shown.append(element.text or "")
        shown.extend(child.tail or "" for child in element)
    return shown


def diagram_outputs(svg: str) -> int:
    root = ElementTree.fromstring(svg[svg.index("<svg") : svg.index("</svg>") + 6])
    return sum(
        1
        for circle in root.iter("{http://www.w3.org/2000/svg}circle")
        if circle.get("cx") == "1119.0" and circle.get("r") == "20"
    )


def _walk(node: Any) -> Iterator[Any]:
    for child in getattr(node, "children", {}).values():
        yield child
        yield from _walk(child)


def assert_neutral_diagram(svg: str) -> None:
    """The Testing diagram shows no learning-mode highlighting."""
    for absent in (
        "Pretrained",
        "From Scratch",
        "already trained",
        "learns now",
        "highlighted =",
        "#C46B2C",
        "#FBE3D2",
        "#B85A1E",
    ):
        assert absent not in svg
    assert "shortcut: each block also passes its input straight ahead" in diagram_texts(svg)
    assert 'fill="#DCE5EF"' in svg
    assert 'class="ic-stage-panels"' in svg


def section_order(app: AppTest, key: str) -> list[str]:
    """Diagrams and button labels inside one keyed card section, in page order."""
    section = next(
        node
        for node in _walk(app.main)
        if type(node).__name__ == "Block" and getattr(node, "key", None) == key
    )
    order = []
    for node in _walk(section):
        kind = type(node).__name__
        if kind == "Button":
            order.append(node.label)
        elif kind == "Markdown" and "ic-network-diagram" in str(node.value):
            order.append("diagram")
    return order


def test_diagrams_sit_above_the_train_and_test_buttons() -> None:
    app = new_app().run()
    assert not app.exception
    assert set(diagrams(app)) == {"training-network", "testing-network"}
    for key, button in (("app-train", "Train model"), ("testing-action", "Test model")):
        order = section_order(app, key)
        assert "diagram" in order and button in order, order
        assert order.index("diagram") < order.index(button)
    assert_neutral_diagram(diagrams(app)["testing-network"])


@pytest.fixture
def local_complex_images(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Generated Complex images, so tests don't depend on downloading CIFAR-10."""

    class LocalCIFAR10:
        class_to_idx = {label: index for index, label in enumerate(examples.PUBLIC_LABELS)}

        def __init__(self, train: bool) -> None:
            self.train = train
            self.targets = [
                index % len(examples.PUBLIC_LABELS)
                for index in range(len(examples.PUBLIC_LABELS) * 100)
            ]

        def __getitem__(self, index: int) -> tuple[Image.Image, int]:
            color = (index % 256, index // 256, 0 if self.train else 1)
            return Image.new("RGB", (32, 32), color), self.targets[index]

    def open_local(root: Path, *, train: bool = True) -> LocalCIFAR10:
        return LocalCIFAR10(train)

    monkeypatch.setattr(examples, "_open_cifar", open_local)
    ui._cached_scene_image_groups.clear()
    try:
        yield
    finally:
        ui._cached_scene_image_groups.clear()


def test_training_diagram_follows_the_image_option_and_learning_mode(
    local_complex_images: None,
) -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    training = diagrams(app)["training-network"]
    labels = diagram_texts(training)
    # Upload your own starts with three unlabeled class cards.
    assert "Your image" in labels
    assert [name for name in labels if name.startswith("Class ")] == [
        "Class 1",
        "Class 2",
        "Class 3",
    ]
    assert diagram_outputs(training) == 3

    app.radio(key="source").set_value("fruits").run()
    labels = diagram_texts(diagrams(app)["training-network"])
    assert "Simple image" in labels
    assert {"apple", "orange", "banana"} <= set(labels)
    assert "Pretrained: already trained, stays fixed" in labels

    app.radio(key="source").set_value("scenes").run()
    labels = diagram_texts(diagrams(app)["training-network"])
    assert "Complex image" in labels
    assert {"airplane", "automobile", "bird"} <= set(labels)

    by_label(app.sidebar.selectbox, "Learning mode").set_value(LearningMode.NOVEL).run()
    labels = diagram_texts(diagrams(app)["training-network"])
    assert "From Scratch: the whole network learns" in labels


def test_testing_diagram_before_training_is_neutral() -> None:
    app = new_app().run()
    by_label(app.sidebar.selectbox, "Learning mode").set_value(LearningMode.NOVEL).run()
    found = diagrams(app)
    assert_neutral_diagram(found["testing-network"])
    assert "Simple image" in diagram_texts(found["testing-network"])
    assert "From Scratch: the whole network learns" in diagram_texts(found["training-network"])


def test_upload_diagram_lists_each_class_card_live() -> None:
    app = new_app().run()
    app.radio(key="source").set_value("upload").run()
    app.text_input(key="label_1").set_value("daisy").run()
    by_label(app.button, "Add class").click().run()
    training = diagrams(app)["training-network"]
    labels = diagram_texts(training)
    assert diagram_outputs(training) == 4
    positions = [labels.index(name) for name in ("daisy", "Class 2", "Class 3", "Class 4")]
    assert positions == sorted(positions)
    assert "4 classes" in labels

    app.button(key="remove_4").click().run()
    assert diagram_outputs(diagrams(app)["training-network"]) == 3


def test_testing_diagram_follows_the_model_selected_in_history(
    small_examples: None,
    local_complex_images: None,
) -> None:
    app = new_app().run()
    configure_tiny_run(app, LearningMode.NOVEL).run()
    train_button(app).click().run()
    app.radio(key="source").set_value("scenes").run()
    train_button(app).click().run()
    assert not app.exception

    # The newest run (scenes, From Scratch) is selected first.
    testing = diagrams(app)["testing-network"]
    labels = diagram_texts(testing)
    assert "Complex image" in labels
    assert_neutral_diagram(testing)
    assert "From Scratch: the whole network learns" in diagram_texts(
        diagrams(app)["training-network"]
    )
    assert {"airplane", "automobile", "bird"} <= set(labels)

    # Changing the sidebar's Learning mode changes only the Training diagram.
    by_label(app.sidebar.selectbox, "Learning mode").set_value(LearningMode.TRANSFER).run()
    assert diagrams(app)["testing-network"] == testing
    assert "Pretrained: already trained, stays fixed" in diagram_texts(
        diagrams(app)["training-network"]
    )

    # Selecting the older fruits run switches the testing diagram to that model.
    app.session_state["training-history-table-2"] = {"selection": {"rows": [1]}}
    app.run()
    labels = diagram_texts(diagrams(app)["testing-network"])
    assert "Simple image" in labels
    assert {"apple", "orange", "banana"} <= set(labels)
    assert_neutral_diagram(diagrams(app)["testing-network"])
    # The training diagram still follows the current Training choices.
    assert "Complex image" in diagram_texts(diagrams(app)["training-network"])
