"""The reader, open investigations and observations of a selected run."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from image_classifier_lab import lesson_ui
from image_classifier_lab.curriculum import SECTION_BY_KEY, SECTIONS, Section
from image_classifier_lab.data import image_fingerprint
from image_classifier_lab.examples import make_shape_dataset, make_shape_test_candidates
from image_classifier_lab.lesson_ui import (
    DONE_KEY,
    LESSON_KEY,
    LESSON_PARAM,
    LabSnapshot,
    jump_script,
)
from image_classifier_lab.measure import RunRecord
from image_classifier_lab.model import LearningMode, create_model
from image_classifier_lab.observations import RunTrace
from image_classifier_lab.training import EpochMetrics, TrainResult

TIMEOUT = 120
CLASS_NAMES = ("circle", "square", "triangle")


class FakeRun:
    """A finished run with a real, untrained model. No training happens."""

    def __init__(self, mode: LearningMode) -> None:
        self.model = create_model(3, mode, weights=None)
        self.class_names = CLASS_NAMES
        self.result = TrainResult(
            history=(EpochMetrics(1, 1.2, 0.3, 1.1, 0.4),),
            confusion=((2, 0, 0), (0, 1, 1), (1, 0, 1)),
            per_class_accuracy=(1.0, 0.5, 0.5),
            trainable_parameters=10,
            total_parameters=20,
        )
        self.device = "cpu"
        self.mode = mode
        self.run_id = 1
        self.val_images = tuple(image for group in make_shape_dataset(2) for image in group.images)
        self.image_fingerprints = frozenset(image_fingerprint(image) for image in self.val_images)


def snapshot(
    trained: FakeRun | None = None,
    *,
    mode: LearningMode = LearningMode.NOVEL,
    batch_size: int = 4,
) -> LabSnapshot:
    return LabSnapshot(
        class_count=3,
        source="upload",
        mode=mode,
        batch_size=batch_size,
        val_percent=20,
        seed=0,
        device_label="CPU",
        device="cpu",
        trained=trained,
        inference_backend="cpu",
        precision="float32",
    )


def record(mode: str = "From Scratch", peak: int | None = None) -> RunRecord:
    return RunRecord(
        mode=mode,
        learning_rate=0.001,
        batch_size=4,
        epochs=2,
        augment=True,
        device_label="CPU",
        seed=0,
        final_train_loss=0.5,
        final_val_loss=0.6,
        final_val_accuracy=0.75,
        mean_train_seconds=0.25,
        mean_val_seconds=0.0,
        images_per_second=None if peak is None else 40.0,
        trainable=10,
        total=20,
        peak_memory_bytes=peak,
    )


def curriculum_script(lab) -> None:
    from image_classifier_lab.lesson_ui import render_curriculum

    render_curriculum(lab)


def open_lessons(lab: LabSnapshot | None = None, page: str | None = None) -> AppTest:
    app = AppTest.from_function(
        curriculum_script, args=(lab or snapshot(),), default_timeout=TIMEOUT
    )
    if page is not None:
        app.query_params[LESSON_PARAM] = page
    return app.run()


def captions(app: AppTest) -> list[str]:
    return [str(item.value) for item in app.caption]


def lesson_title(app: AppTest) -> str:
    return next(str(item.value) for item in app.markdown if item.value.startswith("#### "))


@pytest.mark.parametrize("section", SECTIONS, ids=[section.key for section in SECTIONS])
def test_every_topic_link_opens_just_that_lesson_with_no_prerequisites(section: Section) -> None:
    app = open_lessons(page=section.key)
    assert not app.exception and not app.error and not app.warning
    title = lesson_title(app)
    assert title == f"#### {section.title}"
    text = [item.value for item in app.markdown]
    assert text[text.index(title) + 1] == section.summary
    (details,) = app.expander
    assert details.label == "Lesson material"
    assert not details.proto.expanded
    detail_text = [item.value for item in details.markdown]
    assert title not in detail_text and section.summary not in detail_text
    assert f"##### {section.blocks[0].heading}" in detail_text
    assert f"##### In the lab · {section.investigation.heading}" in detail_text
    assert not app.get("popover") and not app.get("latex")
    assert [item.label for item in details.checkbox] == ["Mark explored"]
    assert not app.checkbox(key=f"done-{section.key}").value
    assert not app.button


def test_reader_selects_the_first_lesson_by_default() -> None:
    app = open_lessons()
    assert not app.exception
    assert lesson_title(app).endswith(SECTIONS[0].title)
    picker = app.button_group(key=LESSON_KEY)
    assert picker.value == SECTIONS[0].key
    assert picker.options == [f"Lesson {section.number}" for section in SECTIONS]
    assert [item.key for item in app.checkbox] == [f"done-{SECTIONS[0].key}"]
    assert not app.button
    assert not app.toggle
    assert not app.get("html") and not app.get("iframe")
    assert not any("The settings stay in the sidebar." in text for text in captions(app))


def test_picker_replaces_bottom_navigation_and_jumps_to_the_lesson_top() -> None:
    app = open_lessons()
    app.button_group(key=LESSON_KEY).set_value(SECTIONS[1].key).run()
    assert lesson_title(app).endswith(SECTIONS[1].title)
    assert not app.button
    app.button_group(key=LESSON_KEY).set_value(SECTIONS[0].key).run()
    assert lesson_title(app).endswith(SECTIONS[0].title)
    assert app.button_group(key=LESSON_KEY).value == SECTIONS[0].key
    assert app.query_params[LESSON_PARAM] == SECTIONS[0].key
    if frames := app.get("iframe"):
        assert [item.proto.srcdoc for item in frames] == [jump_script(2, in_iframe=True)]
    else:
        assert [item.proto.body for item in app.get("html")] == [jump_script(2)]


def test_the_picker_and_the_address_choose_the_lesson() -> None:
    app = open_lessons()
    app.button_group(key=LESSON_KEY).set_value("evaluation").run()
    assert lesson_title(app).endswith(SECTION_BY_KEY["evaluation"].title)
    assert app.query_params[LESSON_PARAM] == "evaluation"

    app.button_group(key=LESSON_KEY).set_value(None).run()
    assert app.button_group(key=LESSON_KEY).value == "evaluation"
    assert lesson_title(app).endswith(SECTION_BY_KEY["evaluation"].title)

    unknown = open_lessons(page="no-such-lesson")
    assert lesson_title(unknown).endswith(SECTIONS[0].title)


def test_progress_keeps_topic_keys_and_ignores_retired_exercises() -> None:
    app = AppTest.from_function(curriculum_script, args=(snapshot(),), default_timeout=TIMEOUT)
    app.session_state[DONE_KEY] = {"learning", "hardware-precision", "hardware-all"}
    app.query_params[LESSON_PARAM] = "learning"
    app.run()
    assert lesson_title(app) == f"#### {SECTION_BY_KEY['learning'].title}"
    assert app.checkbox(key="done-learning").value
    assert app.get("progress")[0].proto.value == int(100 / 8)
    app.button_group(key=LESSON_KEY).set_value("convolutions").run()
    assert lesson_title(app) == f"#### {SECTION_BY_KEY['convolutions'].title}"
    assert not app.checkbox(key="done-convolutions").value
    assert app.session_state[DONE_KEY] == {"learning"}


def test_mark_explored_is_reversible_across_lessons() -> None:
    app = open_lessons()
    first, second = SECTIONS[0], SECTIONS[1]
    assert "0 of 8 lessons explored." in captions(app)

    app.checkbox(key=f"done-{first.key}").check().run()
    assert app.session_state[DONE_KEY] == {first.key}
    assert "1 of 8 lessons explored." in captions(app)
    assert app.button_group(key=LESSON_KEY).options[:2] == ["Lesson 1 ✓", "Lesson 2"]

    app.button_group(key=LESSON_KEY).set_value(second.key).run()
    app.checkbox(key=f"done-{second.key}").check().run()
    assert app.session_state[DONE_KEY] == {first.key, second.key}
    assert app.button_group(key=LESSON_KEY).options[:2] == ["Lesson 1 ✓", "Lesson 2 ✓"]

    app.button_group(key=LESSON_KEY).set_value(first.key).run()
    assert app.checkbox(key=f"done-{first.key}").value is True
    app.checkbox(key=f"done-{first.key}").uncheck().run()
    assert app.session_state[DONE_KEY] == {second.key}
    assert "1 of 8 lessons explored." in captions(app)
    assert app.button_group(key=LESSON_KEY).options[:2] == ["Lesson 1", "Lesson 2 ✓"]


def test_moving_light_changes_which_cells_respond_without_changing_the_total() -> None:
    app = open_lessons(page="images")
    assert any("2, 2 and 7 pulses. Total: 11." in text for text in captions(app))
    app.radio(key="light-spot").set_value("Bottom")
    app.radio(key="tile-view").set_value("Numbers")
    app.slider(key="tile-swaps").set_value(4).run()
    assert not app.exception
    assert any("7, 2 and 2 pulses. Total: 11." in text for text in captions(app))
    assert any("plus sign" in text and "0 9 0 / 9 9 9 / 0 9 0" in text for text in captions(app))


def test_changing_a_weight_is_distinct_from_changing_a_message() -> None:
    app = open_lessons(page="neuron")
    app.slider(key="pulses").set_value(0)
    app.slider(key="middle-weight").set_value(-2).run()
    assert not app.exception
    assert any("The cell sends 1 " in text for text in captions(app))
    assert any("Score: -2." in text for text in captions(app))


def test_one_connection_changes_only_one_score_and_restores_the_original() -> None:
    app = open_lessons(snapshot(FakeRun(LearningMode.TRANSFER)), "neuron")
    original = app.table[0].value["Original score"].tolist()
    app.slider(key="strength").set_value(0).run()
    changed = app.table[0].value["At 0% strength"].tolist()
    assert sum(a != b for a, b in zip(original, changed, strict=True)) == 1
    app.slider(key="strength").set_value(100).run()
    assert app.table[0].value["At 100% strength"].tolist() == original
    app.slider(key="decision-image-1").set_value(3).run()
    assert not app.exception
    assert app.table[0].value["Original score"].tolist() != original


def test_turning_the_edge_changes_the_response_and_the_maps_use_the_saved_run() -> None:
    lab = snapshot(FakeRun(LearningMode.TRANSFER), mode=LearningMode.NOVEL)
    app = open_lessons(lab, "convolutions")
    assert any("a strong response" in text for text in captions(app))
    app.slider(key="window-size").set_value(100)
    app.radio(key="edge-direction").set_value("Sideways")
    app.slider(key="layer-image-1").set_value(5)
    app.slider(key="early-filter").set_value(2).run()
    assert not app.exception
    assert any("whole circle" in text for text in captions(app))
    assert any("no response" in text for text in captions(app))
    assert any(
        "Run 1 (Pretrained)" in text and "triangle" in text and "Early filter 2" in text
        for text in captions(app)
    )


def test_a_missing_layer_is_reported_instead_of_showing_invented_filters() -> None:
    run = FakeRun(LearningMode.NOVEL)
    del run.model.conv1
    app = open_lessons(snapshot(run), "convolutions")
    assert not app.exception
    assert "conv1" in app.error[0].value
    assert not any("Early filter" in text for text in captions(app))


def test_feedback_and_batches_are_examples_but_loss_comes_from_the_run() -> None:
    app = open_lessons(snapshot(FakeRun(LearningMode.TRANSFER)), "learning")
    app.radio(key="throw").set_value("Twice the miss")
    app.slider(key="batch-step").set_value(6).run()
    assert not app.exception
    assert any("4.0, 16.0, 4.0" in text for text in captions(app))
    assert any("Group 6 of 6" in text and "6 set aside" in text for text in captions(app))
    assert app.table[0].value["Training"].tolist() == ["1.200"]
    assert app.table[0].value["Validation"].tolist() == ["1.100"]


def test_batch_size_that_cannot_run_is_reported_in_the_pass_lesson() -> None:
    app = open_lessons(snapshot(batch_size=1), "learning")
    assert not app.exception
    assert app.error


def test_color_pair_excludes_seen_pictures_and_follows_the_trained_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = FakeRun(LearningMode.NOVEL)
    circles = make_shape_test_candidates(4)[0].images
    run.image_fingerprints |= {image_fingerprint(circles[0])}
    pictures: list[Image.Image] = []
    observe = lesson_ui.observe

    def capture(model, image):
        assert model is run.model
        pictures.append(image)
        return observe(model, image)

    monkeypatch.setattr(lesson_ui, "observe", capture)
    other = open_lessons(
        replace(snapshot(run), source="shapes", trained_source="public"), "dynamics"
    )
    assert not other.exception and not pictures
    app = open_lessons(replace(snapshot(run), trained_source="shapes"), "dynamics")
    assert any("4 of 6 validation pictures" in item.value for item in app.markdown)
    red, blue = pictures
    assert red.tobytes() == circles[1].tobytes()
    assert red.tobytes() != blue.tobytes()
    app.slider(key="triangle-view").set_value(6)
    app.radio(key="recolor").set_value("square").run()
    assert not app.exception
    assert len(pictures) == 4
    assert len([text for text in captions(app) if text.startswith("Scores:")]) == 2


def test_no_comparison_or_setup_message_until_there_are_two_runs() -> None:
    trace = RunTrace(1, LearningMode.TRANSFER, (EpochMetrics(1, 0.5, 0.7, 0.3, 0.8),))
    for runs in ((), (trace,)):
        app = open_lessons(replace(snapshot(), latest_runs=runs), "transfer")
        assert not app.exception and not app.warning and not app.info
        assert not app.table and not app.selectbox
        assert len(app.get("image")) == 2
        assert any("fresh **Pretrained** run" in text.value for text in app.markdown)


def test_experience_reveals_the_new_clue_and_uses_the_real_counts() -> None:
    app = open_lessons(page="transfer")
    app.radio(key="bird-story").set_value("A friend's tip").run()
    assert not app.exception
    assert any("pale stripe" in text for text in captions(app))
    assert any("1,539" in text and "11,178,051" in text for text in captions(app))


def test_made_up_scores_and_mistakes_are_distinct_from_validation() -> None:
    app = open_lessons(page="evaluation")
    app.slider(key="softmax-0").set_value(0.5)
    app.slider(key="softmax-2").set_value(0.5)
    app.selectbox(key="matrix-row").set_value("square").run()
    assert not app.exception
    assert any(text.count("33.3%") == 3 for text in captions(app))
    assert any("made-up results" in text and "1 called circle" in text for text in captions(app))

    actual = open_lessons(snapshot(FakeRun(LearningMode.NOVEL)), "evaluation")
    assert any("No mistakes in this row" in text for text in captions(actual))
    actual.selectbox(key="matrix-row").set_value("square").run()
    assert any(
        "Run 1" in text and "1 of 2 correct (50%)" in text and "1 called triangle" in text
        for text in captions(actual)
    )


def test_hardware_lessons_list_devices_and_runs() -> None:
    lab = replace(snapshot(), training_records=(record(), record("Pretrained", peak=2048)))
    app = open_lessons(lab, "hardware")
    assert not app.exception
    assert any(text.startswith("CUDA peak") for text in captions(app))
    timing = app.table[0].value
    assert list(timing["Mode"]) == ["From Scratch", "Pretrained"]
    assert list(timing["Train s/epoch"]) == ["0.25", "0.25"]
    assert list(timing["CUDA peak"])[0] == "—"
    assert list(timing["CUDA peak"])[1] != "—"
    assert list(timing["Images/s"]) == ["—", "40.0"]


def test_seconds_and_rate_formatting() -> None:
    assert lesson_ui._seconds(0) == "—"
    assert lesson_ui._seconds(1.234) == "1.23"
    assert lesson_ui._seconds(12.34) == "12.3"
    assert lesson_ui._rate(None) == "—"
    assert lesson_ui._rate(3.14159) == "3.1"
