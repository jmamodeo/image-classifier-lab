"""The lesson reader, exercises, interactive demos, and the run log."""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from image_classifier_lab import lesson_ui
from image_classifier_lab.curriculum import SECTION_BY_KEY, SECTIONS
from image_classifier_lab.lesson_ui import (
    DONE_KEY,
    LESSON_KEY,
    LESSON_PARAM,
    RUN_LOG_KEY,
    SHOW_LESSON_KEY,
    LabSnapshot,
    jump_script,
)
from image_classifier_lab.measure import RunRecord
from image_classifier_lab.model import LearningMode, create_model
from image_classifier_lab.training import EpochMetrics, TrainResult

TIMEOUT = 120
CLASS_NAMES = ("circle", "square", "triangle")


class FakeRun:
    """A finished run with a real, untrained model. No training happens."""

    def __init__(self, mode: LearningMode, signature: tuple[object, ...]) -> None:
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
        self.signature = signature
        self.mode = mode
        self.details = "details"


def snapshot(
    trained: FakeRun | None = None,
    *,
    signature: tuple[object, ...] | None = (1,),
    mode: LearningMode = LearningMode.NOVEL,
    batch_size: int = 4,
) -> LabSnapshot:
    return LabSnapshot(
        class_count=3,
        source="shapes",
        mode=mode,
        batch_size=batch_size,
        val_percent=20,
        seed=0,
        device_label="CPU",
        device="cpu",
        signature=signature,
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


def curriculum_script(lab):  # noqa: ANN001
    from image_classifier_lab.lesson_ui import render_curriculum

    render_curriculum(lab)


def section_script(lab, page):  # noqa: ANN001
    from image_classifier_lab.curriculum import SECTION_BY_KEY
    from image_classifier_lab.lesson_ui import _render_section, _sync_exercise_done

    _sync_exercise_done()
    _render_section(SECTION_BY_KEY[page], lab)


def run_log_script() -> None:
    from image_classifier_lab.lesson_ui import render_run_log

    render_run_log()


def open_lessons(lab: LabSnapshot | None = None, page: str | None = None) -> AppTest:
    if page is not None:
        return AppTest.from_function(
            section_script, args=(lab or snapshot(), page), default_timeout=TIMEOUT
        ).run()
    return AppTest.from_function(
        curriculum_script, args=(lab or snapshot(),), default_timeout=TIMEOUT
    ).run()


def captions(app: AppTest) -> list[str]:
    return [str(item.value) for item in app.caption]


@pytest.mark.parametrize("section", SECTIONS, ids=[section.key for section in SECTIONS])
def test_every_lesson_renders(section: object) -> None:
    key = section.key  # type: ignore[attr-defined]
    app = open_lessons(page=key)
    assert not app.exception
    assert app.subheader[0].value.endswith(section.title)  # type: ignore[attr-defined]
    assert app.checkbox(key=f"done-{key}").value is False


@pytest.mark.parametrize("mode", [LearningMode.NOVEL, LearningMode.TRANSFER])
def test_lessons_that_read_a_run_describe_its_filters_and_matrix(mode: LearningMode) -> None:
    lab = snapshot(FakeRun(mode, (1,)), mode=mode)
    filters = open_lessons(lab, "convolutions")
    assert not filters.exception
    assert any(f"latest {mode.title} run" in text for text in captions(filters))
    assert not any("sidebar has changed" in text for text in captions(filters))

    evaluation = open_lessons(lab, "evaluation")
    assert not evaluation.exception
    assert "**Your latest run**" in [item.value for item in evaluation.markdown]
    assert not evaluation.warning


def test_stale_run_is_flagged_in_the_lessons() -> None:
    lab = snapshot(FakeRun(LearningMode.NOVEL, (1,)), signature=(2,))
    assert any(
        "sidebar has changed" in text for text in captions(open_lessons(lab, "convolutions"))
    )
    assert open_lessons(lab, "evaluation").warning


def test_evaluation_lesson_asks_for_a_run_when_there_is_none() -> None:
    app = open_lessons(page="evaluation")
    assert any("Train in the lab" in item.value for item in app.info)


def test_a_model_without_conv1_falls_back_to_the_random_filters() -> None:
    lab = snapshot(FakeRun(LearningMode.NOVEL, (1,)))
    del lab.trained.model.conv1  # type: ignore[union-attr]
    app = open_lessons(lab, "convolutions")
    assert not app.exception
    assert any(text.startswith("No trained model yet") for text in captions(app))


def test_batch_size_that_cannot_run_is_reported_in_the_epoch_lesson() -> None:
    app = open_lessons(snapshot(batch_size=1), "dynamics")
    assert not app.exception
    assert app.error


def lesson_title(app: AppTest) -> str:
    """The heading of the one lesson on the page: the subheader after "Lessons"."""
    return str(app.subheader[1].value)


def button_keys(app: AppTest) -> list[str]:
    return [str(button.key) for button in app.button]


def test_reader_opens_on_the_first_lesson_only() -> None:
    app = open_lessons()
    assert not app.exception
    assert not app.expander
    picker = app.button_group(key=LESSON_KEY)
    assert picker.value == SECTIONS[0].key
    assert picker.options == [f"{section.number} {section.short}" for section in SECTIONS]
    assert lesson_title(app).endswith(SECTIONS[0].title)
    assert [item.key for item in app.checkbox] == [f"done-{SECTIONS[0].key}"]
    assert button_keys(app) == ["lesson-next"]
    assert app.toggle(key=SHOW_LESSON_KEY).value is True
    assert not app.get("iframe")


def test_next_and_previous_move_one_lesson_and_jump_to_its_top() -> None:
    app = open_lessons()
    app.button(key="lesson-next").click().run()
    assert lesson_title(app).endswith(SECTIONS[1].title)
    assert app.button_group(key=LESSON_KEY).value == SECTIONS[1].key
    assert app.query_params[LESSON_PARAM] == SECTIONS[1].key
    assert button_keys(app) == ["lesson-previous", "lesson-next"]
    assert [item.proto.srcdoc for item in app.get("iframe")] == [jump_script(1)]

    app.run()
    assert not app.get("iframe")

    app.button(key="lesson-previous").click().run()
    assert lesson_title(app).endswith(SECTIONS[0].title)
    assert [item.proto.srcdoc for item in app.get("iframe")] == [jump_script(2)]


def test_the_picker_and_the_address_choose_the_lesson() -> None:
    app = open_lessons()
    app.button_group(key=LESSON_KEY).set_value("evaluation").run()
    assert lesson_title(app).endswith(SECTION_BY_KEY["evaluation"].title)
    assert app.query_params[LESSON_PARAM] == "evaluation"

    app.button_group(key=LESSON_KEY).set_value(None).run()
    assert app.button_group(key=LESSON_KEY).value == "evaluation"
    assert lesson_title(app).endswith(SECTION_BY_KEY["evaluation"].title)

    linked = AppTest.from_function(curriculum_script, args=(snapshot(),), default_timeout=TIMEOUT)
    linked.query_params[LESSON_PARAM] = "hardware"
    linked.run()
    assert lesson_title(linked).endswith(SECTION_BY_KEY["hardware"].title)
    assert "lesson-previous" in button_keys(linked)
    assert "lesson-next" not in button_keys(linked)

    unknown = AppTest.from_function(curriculum_script, args=(snapshot(),), default_timeout=TIMEOUT)
    unknown.query_params[LESSON_PARAM] = "no-such-lesson"
    unknown.run()
    assert lesson_title(unknown).endswith(SECTIONS[0].title)


def test_hiding_the_lesson_keeps_the_picker_and_progress() -> None:
    app = open_lessons()
    app.toggle(key=SHOW_LESSON_KEY).set_value(False).run()
    assert [item.value for item in app.subheader] == ["Lessons"]
    assert app.get("progress")
    assert any("lesson is hidden" in text for text in captions(app))
    assert not app.button

    app.button_group(key=LESSON_KEY).set_value("neuron").run()
    assert app.toggle(key=SHOW_LESSON_KEY).value is True
    assert lesson_title(app).endswith(SECTION_BY_KEY["neuron"].title)


def test_progress_counts_completed_exercises() -> None:
    app = open_lessons()
    assert app.get("progress")[0].proto.value == 0
    app.checkbox(key="done-images").check().run()
    assert app.get("progress")[0].proto.value == int(100 / len(lesson_ui._EXERCISE_IDS))


def test_exercise_checkbox_persists_across_lessons() -> None:
    app = open_lessons()
    first, second = SECTIONS[0], SECTIONS[1]
    total = sum(len(section.exercise_items()) for section in SECTIONS)
    assert f"0 of {total} exercises marked done." in captions(app)

    app.checkbox(key=f"done-{first.key}").check().run()
    assert app.session_state[DONE_KEY] == {first.key}
    assert f"1 of {total} exercises marked done." in captions(app)
    assert app.button_group(key=LESSON_KEY).options[0] == f"1 {first.short} ✓"

    app.button(key="lesson-next").click().run()
    app.checkbox(key=f"done-{second.key}").check().run()
    assert app.session_state[DONE_KEY] == {first.key, second.key}

    app.button(key="lesson-previous").click().run()
    assert app.checkbox(key=f"done-{first.key}").value is True
    app.checkbox(key=f"done-{first.key}").uncheck().run()
    assert app.session_state[DONE_KEY] == {second.key}
    assert f"1 of {total} exercises marked done." in captions(app)


def test_exercise_answer_is_inside_a_popover() -> None:
    app = open_lessons(page="images")
    popover = app.get("popover")[0]
    assert popover.proto.popover.label == "Show the check"
    assert SECTION_BY_KEY["images"].exercise.answer in [item.value for item in popover.markdown]


def test_pixel_slider_changes_the_reported_pixel() -> None:
    app = open_lessons(page="images")
    before = [text for text in captions(app) if text.startswith("This pixel is row")]
    app.slider(key="norm-pixel").set_value(63).run()
    after = [text for text in captions(app) if text.startswith("This pixel is row")]
    assert not app.exception
    assert before and after and before != after


def test_neuron_bias_changes_the_output() -> None:
    app = open_lessons(page="neuron")
    first = [text for text in captions(app) if "Products:" in text]
    app.slider(key="neuron-bias").set_value(1.0).run()
    second = [text for text in captions(app) if "Products:" in text]
    assert not app.exception
    assert first != second


def test_softmax_shares_sum_to_one_after_moving_a_score() -> None:
    app = open_lessons(page="neuron")
    app.slider(key="softmax-0").set_value(-3.0).run()
    assert not app.exception
    assert any(text.endswith("Sum 1.000.") for text in captions(app))


def test_toy_step_and_convolution_sliders_rerender() -> None:
    descent = open_lessons(page="learning")
    descent.select_slider(key="toy-step").set_value(0.5).run()
    assert not descent.exception

    conv = open_lessons(page="convolutions")
    conv.slider(key="conv-row").set_value(0)
    conv.slider(key="conv-col").set_value(20).run()
    assert not conv.exception


def test_hardware_lessons_list_devices_and_runs() -> None:
    app = AppTest.from_function(
        section_script, args=(snapshot(), "hardware"), default_timeout=TIMEOUT
    )
    app.session_state[RUN_LOG_KEY] = (record(), record("Pretrained", peak=2048))
    app.run()
    assert not app.exception
    assert any(text.startswith("CUDA peak is the allocator") for text in captions(app))
    assert any("CUDA peak" in table.value.columns for table in app.table)


def test_run_log_is_empty_before_the_first_run() -> None:
    app = AppTest.from_function(run_log_script, default_timeout=TIMEOUT).run()
    assert not app.exception
    assert captions(app)[0].startswith("No runs yet")
    assert not app.table


def test_run_log_shows_settings_results_and_timing() -> None:
    app = AppTest.from_function(run_log_script, default_timeout=TIMEOUT)
    app.session_state[RUN_LOG_KEY] = (record(), record("Pretrained"), "not a record")
    app.run()
    assert not app.exception
    runs, timing = (table.value for table in app.table)
    assert list(runs["Mode"]) == ["From Scratch", "Pretrained"]
    assert list(runs["Val acc."]) == ["75%", "75%"]
    assert list(runs["Augment"]) == ["on", "on"]
    assert list(timing["Train s/epoch"]) == ["0.25", "0.25"]
    assert list(timing["Images/s"]) == ["—", "—"]
    assert "CUDA peak" not in timing.columns


def test_run_log_shows_the_cuda_peak_when_any_run_has_one() -> None:
    app = AppTest.from_function(run_log_script, default_timeout=TIMEOUT)
    app.session_state[RUN_LOG_KEY] = (record(), record(peak=3 * 1024 * 1024))
    app.run()
    timing = app.table[1].value
    assert list(timing["CUDA peak"])[0] == "—"
    assert list(timing["CUDA peak"])[1] != "—"
    assert list(timing["Images/s"]) == ["—", "40.0"]


def test_run_log_keeps_only_the_latest_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, object] = {}
    monkeypatch.setattr(lesson_ui.st, "session_state", store)
    for _ in range(lesson_ui._RUN_LIMIT + 3):
        lesson_ui.append_run(record())
    assert len(lesson_ui.run_log()) == lesson_ui._RUN_LIMIT


def test_seconds_and_rate_formatting() -> None:
    assert lesson_ui._seconds(0) == "—"
    assert lesson_ui._seconds(1.234) == "1.23"
    assert lesson_ui._seconds(12.34) == "12.3"
    assert lesson_ui._rate(None) == "—"
    assert lesson_ui._rate(3.14159) == "3.1"


def test_groups_skip_empty_parts() -> None:
    labels, values = lesson_ui._groups([("conv1", 5), ("fc", 0)], {})
    assert len(labels) == 1
    assert values == [5]
