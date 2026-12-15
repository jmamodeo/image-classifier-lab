"""Draw the curriculum. The training lab stays in ``image_classifier_lab.ui``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
import torch
from matplotlib.figure import Figure
from PIL import Image
from torch import nn

from image_classifier_lab.coreml import (
    COMPUTE_UNITS,
    MEASURE_RUNS,
    WARMUP_RUNS,
    Export,
    Precision,
    benchmark_export,
)
from image_classifier_lab.curriculum import (
    SECTION_BY_KEY,
    SECTIONS,
    Block,
    Exercise,
    Section,
    keep_sentence,
    visual_names,
)
from image_classifier_lab.data import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    describe_split,
    image_to_model_input,
    prepare_image,
    split_dataset,
)
from image_classifier_lab.demos import (
    NEURON_BIAS,
    NEURON_INPUTS,
    NEURON_WEIGHTS,
    TOY_CONFUSION,
    TOY_NAMES,
    VERTICAL_EDGE,
    confusion_reading,
    grayscale,
    interesting_crop,
    neuron,
    pixel_pipeline,
    softmax,
)
from image_classifier_lab.diagrams import (
    conv1_feature_maps,
    display_filters,
    novel_conv1_weight,
    plot_bars,
    plot_batch_layout,
    plot_channel_planes,
    plot_convolution,
    plot_cross_entropy,
    plot_descent,
    plot_epoch_strip,
    plot_eye,
    plot_feature_maps,
    plot_filter_tiles,
    plot_memory_parts,
    plot_neuron,
    plot_normalization,
    plot_number_grid,
    plot_overfit_sketch,
    plot_residual,
    plot_retina,
    plot_softmax,
    varying_indexes,
)
from image_classifier_lab.errors import TrainingError
from image_classifier_lab.examples import make_shape_dataset
from image_classifier_lab.hardware import INFERENCE_LABELS
from image_classifier_lab.measure import (
    MEASURE_NOTES,
    Analysis,
    RunRecord,
    adam_step_defaults,
    analysis_for_mode,
    format_bytes,
    format_count,
    group_label,
    resnet18_structure,
)
from image_classifier_lab.model import LearningMode, architecture_parameter_counts
from image_classifier_lab.plots import VAL_COLOR, plot_confusion
from image_classifier_lab.training import TrainResult, resolve_batching

DONE_KEY = "curriculum_done"
# The lesson picker's widget key, and the page-address parameter that mirrors it.
LESSON_KEY = "lesson"
LESSON_PARAM = "lesson"
SHOW_LESSON_KEY = "lesson-shown"
LESSONS_ANCHOR = "lessons"
_JUMP_KEY = "_lesson_jumps"
_JUMPED_KEY = "_lesson_jumped"
RUN_LOG_KEY = "run_log"
_RUN_LIMIT = 8
_EXERCISE_IDS = frozenset(key for section in SECTIONS for key, _ in section.exercise_items())


class TrainedRun(Protocol):
    """The fields of a finished run the lessons read. The lab owns the object."""

    model: torch.nn.Module
    class_names: tuple[str, ...]
    result: TrainResult
    device: str
    signature: tuple[object, ...]
    mode: LearningMode
    details: str
    val_images: tuple[Image.Image, ...]


@dataclass(frozen=True)
class LabSnapshot:
    """What the lessons need from the sidebar and the latest run."""

    class_count: int
    source: str
    mode: LearningMode
    batch_size: int
    val_percent: int
    seed: int
    device_label: str
    device: str
    signature: tuple[object, ...] | None
    trained: TrainedRun | None
    inference_backend: str | None
    precision: Precision


def run_log() -> tuple[RunRecord, ...]:
    stored = st.session_state.get(RUN_LOG_KEY, ())
    return tuple(item for item in stored if isinstance(item, RunRecord))


def append_run(record: RunRecord) -> None:
    """Keep the latest runs so an exercise can compare them."""
    st.session_state[RUN_LOG_KEY] = (*run_log(), record)[-_RUN_LIMIT:]


def render_run_log() -> None:
    """The recent-runs tables. Empty until the first successful training."""
    records = run_log()
    if not records:
        st.caption("No runs yet. After you train, the last few results stay in this table.")
        return
    st.caption("Newest run last. The charts above still show only the latest one.")
    st.table(
        {
            "Mode": [item.mode for item in records],
            "LR": [f"{item.learning_rate:.4g}" for item in records],
            "Batch": [item.batch_size for item in records],
            "Epochs": [item.epochs for item in records],
            "Augment": ["on" if item.augment else "off" for item in records],
            "Device": [item.device_label for item in records],
            "Train loss": [f"{item.final_train_loss:.3f}" for item in records],
            "Val loss": [f"{item.final_val_loss:.3f}" for item in records],
            "Val acc.": [f"{item.final_val_accuracy:.0%}" for item in records],
        }
    )
    timing: dict[str, list[object]] = {
        "Mode": [item.mode for item in records],
        "Batch": [item.batch_size for item in records],
        "Device": [item.device_label for item in records],
        "Train s/epoch": [_seconds(item.mean_train_seconds) for item in records],
        "Val s/epoch": [_seconds(item.mean_val_seconds) for item in records],
        "Images/s": [_rate(item.images_per_second) for item in records],
    }
    if any(item.peak_memory_bytes for item in records):
        timing["CUDA peak"] = [
            format_bytes(item.peak_memory_bytes) if item.peak_memory_bytes else "—"
            for item in records
        ]
    st.table(timing)
    st.caption(
        "Images per second counts training images scored, divided by the training "
        "pass. That pass includes loading the images and the optimizer step. "
        "Validation seconds are the holdout pass and are not in the images/s figure."
    )


def render_curriculum(snapshot: LabSnapshot) -> None:
    """One lesson at a time, above the separately rendered classifier lab.

    Only the chosen lesson runs, so its diagrams are the only ones drawn. The
    choice lives in the page address too, so a refresh or a link keeps it.
    """
    _sync_exercise_done()
    st.subheader("Lessons", anchor=LESSONS_ANCHOR)
    st.caption(
        "Read one lesson at a time. Its exercises name the sidebar settings to "
        "change, and you try them in the Classifier below."
    )
    completed = _exercise_done()
    done = len(completed & _EXERCISE_IDS)
    st.progress(done / len(_EXERCISE_IDS))
    st.caption(f"{done} of {len(_EXERCISE_IDS)} exercises marked done.")
    current = _current_lesson()
    st.segmented_control(
        "Lesson",
        options=[section.key for section in SECTIONS],
        format_func=lambda key: _lesson_label(SECTION_BY_KEY[key], completed),
        key=LESSON_KEY,
        on_change=_lesson_picked,
        label_visibility="collapsed",
    )
    if SHOW_LESSON_KEY not in st.session_state:
        st.session_state[SHOW_LESSON_KEY] = True
    st.toggle("Show lesson", key=SHOW_LESSON_KEY)
    if st.session_state[SHOW_LESSON_KEY]:
        section = SECTION_BY_KEY[current]
        _render_section(section, snapshot)
        _lesson_steps(section)
    else:
        st.caption("The lesson is hidden. Turn on Show lesson, or pick a lesson, to read it.")
    _jump_to_lessons()


def _lesson_label(section: Section, completed: set[str]) -> str:
    finished = all(key in completed for key, _ in section.exercise_items())
    return f"{section.number} {section.short}{' ✓' if finished else ''}"


def _current_lesson() -> str:
    """The picked lesson. A cleared picker keeps the last one; a new visit reads the URL."""
    chosen = st.session_state.get(LESSON_KEY)
    if chosen not in SECTION_BY_KEY:
        asked = st.query_params.get(LESSON_PARAM)
        chosen = asked if asked in SECTION_BY_KEY else SECTIONS[0].key
        st.session_state[LESSON_KEY] = chosen
    return str(chosen)


def _lesson_picked() -> None:
    chosen = st.session_state.get(LESSON_KEY)
    if chosen in SECTION_BY_KEY:
        _opened(str(chosen))


def open_lesson(key: str) -> None:
    """Show one lesson. Used by the Previous and Next buttons."""
    st.session_state[LESSON_KEY] = key
    _opened(key)


def _opened(key: str) -> None:
    st.query_params[LESSON_PARAM] = key
    st.session_state[SHOW_LESSON_KEY] = True
    st.session_state[_JUMP_KEY] = st.session_state.get(_JUMP_KEY, 0) + 1


def _lesson_steps(section: Section) -> None:
    index = SECTIONS.index(section)
    back, forward = st.columns(2)
    if index > 0:
        previous = SECTIONS[index - 1]
        with back:
            st.button(
                f"← Lesson {previous.number}: {previous.short}",
                key="lesson-previous",
                on_click=open_lesson,
                args=(previous.key,),
            )
    if index + 1 < len(SECTIONS):
        following = SECTIONS[index + 1]
        with forward:
            st.button(
                f"Lesson {following.number}: {following.short} →",
                key="lesson-next",
                type="primary",
                on_click=open_lesson,
                args=(following.key,),
            )


def jump_script(nonce: int) -> str:
    """Scroll the page back to the lesson heading if it is above the window.

    Streamlit keeps the scroll position when the page changes, so a long
    lesson left from its Next button would open partway down the next one.
    The nonce makes each request new, so the browser runs it again.
    """
    return (
        f"<script>/* lesson change {nonce} */\n"
        f"const heading = window.parent.document.getElementById({LESSONS_ANCHOR!r});\n"
        "if (heading && heading.getBoundingClientRect().top < 0) {\n"
        '  heading.scrollIntoView({behavior: "smooth", block: "start"});\n'
        "}\n"
        "</script>"
    )


def _jump_to_lessons() -> None:
    requested = st.session_state.get(_JUMP_KEY, 0)
    if requested == st.session_state.get(_JUMPED_KEY, 0):
        return
    st.session_state[_JUMPED_KEY] = requested
    script = jump_script(requested)
    # Newer Streamlit runs inline HTML through st.iframe; components.html is deprecated there.
    iframe = getattr(st, "iframe", None)
    if iframe is not None:
        iframe(script, height="content")
    else:
        components.html(script, height=0)


def _exercise_done() -> set[str]:
    """IDs whose exercise checkbox is checked.

    Keep a durable record separate from the checkbox widget state.
    """
    stored = st.session_state.get(DONE_KEY)
    if not isinstance(stored, set):
        stored = set()
        st.session_state[DONE_KEY] = stored
    return stored


def _sync_exercise_done() -> None:
    """Copy any checkbox that is still in state into the durable set."""
    done = _exercise_done()
    for exercise_id in _EXERCISE_IDS:
        widget_key = f"done-{exercise_id}"
        if widget_key not in st.session_state:
            continue
        if st.session_state[widget_key]:
            done.add(exercise_id)
        else:
            done.discard(exercise_id)


def _render_section(section: Section, snapshot: LabSnapshot) -> None:
    st.subheader(f"{section.number} of {len(SECTIONS)}  ·  {section.title}")
    with st.container(border=True):
        st.markdown("**Learning objectives**")
        for objective in section.objectives:
            st.markdown(f"- {objective}")
    for block in section.blocks:
        _render_block(block, snapshot)
    for exercise_id, exercise in section.exercise_items():
        _render_exercise(exercise, exercise_id)
    st.caption(
        "Use the Classifier below the lessons to try this exercise. "
        "The settings stay in the sidebar."
    )


def _render_block(block: Block, snapshot: LabSnapshot) -> None:
    if block.heading:
        st.markdown(f"**{block.heading}**")
    for paragraph in block.paragraphs:
        st.write(paragraph)
    if block.formula:
        st.latex(block.formula)
    if not block.visual:
        return
    renderer = VISUAL_RENDERERS.get(block.visual)
    if renderer is None:
        raise KeyError(f"no diagram named {block.visual}")
    renderer(snapshot)


def _render_exercise(exercise: Exercise, exercise_id: str) -> None:
    with st.container(border=True):
        st.markdown("**Exercise**")
        st.markdown("What to do")
        st.write(exercise.instructions)
        st.markdown("Leave at the defaults")
        st.write(keep_sentence(exercise.changed))
        st.markdown("What to look for")
        st.write(exercise.look_for)
        st.markdown("Check")
        st.write(exercise.question)
        with st.popover("Show the check"):
            st.write(exercise.answer)
        widget_key = f"done-{exercise_id}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = exercise_id in _exercise_done()
        st.checkbox("Mark this exercise done", key=widget_key)


def _show(figure: Figure) -> None:
    try:
        st.pyplot(figure)
    finally:
        plt.close(figure)


def _teaching_image():
    cached = st.session_state.get("_teaching_circle")
    if cached is not None:
        return cached
    image = prepare_image(make_shape_dataset()[0].images[0])
    st.session_state["_teaching_circle"] = image
    return image


def _run_matches(snapshot: LabSnapshot) -> bool:
    trained = snapshot.trained
    if trained is None or snapshot.signature is None:
        return False
    return snapshot.signature == trained.signature


def _triangle_image():
    cached = st.session_state.get("_teaching_triangle")
    if cached is not None:
        return cached
    image = prepare_image(make_shape_dataset()[2].images[0])
    st.session_state["_teaching_triangle"] = image
    return image


def _eye(_snapshot: LabSnapshot) -> None:
    _show(plot_eye(_triangle_image()))
    st.caption(
        "A schematic, not to scale: the real picture on the retina is far smaller. One of "
        "the built-in triangle drawings stands in for the scene. Rays from its top and bottom "
        "edges bend most at the cornea and a little more at the lens, then meet on the retina "
        "upside down and reversed left to right."
    )


def _retina(_snapshot: LabSnapshot) -> None:
    _show(plot_retina())
    st.caption(
        "A simplified schematic, not to scale. Light crosses the inner layers to reach the "
        "photoreceptors at the back; signals travel the other way. At the fovea the inner "
        "layers are pushed aside, which forms the pit. Each foveal cone has output cells of "
        "its own, drawn as one path here but really an ON path and an OFF path. Farther out, "
        "rods and cones are interleaved, not grouped as drawn, and rod signals reach ganglion "
        "cells by way of amacrine cells. The tick marks stand for pulses; they are not a "
        "recording."
    )


def _channels(_snapshot: LabSnapshot) -> None:
    image = _teaching_image()
    _show(plot_channel_planes(image))
    crop, origin = interesting_crop(image, 8)
    _show(plot_number_grid(crop))
    st.caption(
        f"An 8×8 patch of the red channel, top-left at row {origin[0]}, "
        f"column {origin[1]} of the resized drawing. The numbers are 0–255, "
        "before scaling and normalization."
    )


def _tensor(_snapshot: LabSnapshot) -> None:
    _show(plot_batch_layout(IMAGE_SIZE))


def _normalize(_snapshot: LabSnapshot) -> None:
    image = _teaching_image()
    crop, origin = interesting_crop(image, 8)
    index = int(
        st.slider("Pixel in the 8×8 patch", min_value=0, max_value=63, value=0, key="norm-pixel")
    )
    row, column = divmod(index, 8)
    rgb = crop[row][column]
    unit, normalized = pixel_pipeline(rgb)
    scaled, shifted = plot_normalization(rgb, unit, normalized)
    _show(scaled)
    _show(shifted)
    st.caption(
        f"This pixel is row {origin[0] + row}, column {origin[1] + column}. "
        f"ImageNet mean {IMAGENET_MEAN}. ImageNet standard deviation {IMAGENET_STD}."
    )


def _neuron(_snapshot: LabSnapshot) -> None:
    bias = float(
        st.slider(
            "Bias",
            min_value=-1.0,
            max_value=1.0,
            value=float(NEURON_BIAS),
            step=0.1,
            key="neuron-bias",
        )
    )
    _show(plot_neuron(NEURON_INPUTS, NEURON_WEIGHTS, bias))
    parts, total = neuron(NEURON_INPUTS, NEURON_WEIGHTS, bias)
    pretty = ", ".join(f"{value:.2f}" for value in parts)
    st.caption(
        f"Inputs {NEURON_INPUTS}, weights {NEURON_WEIGHTS}. Products: {pretty}. Output {total:.2f}."
    )


def _final_layer(snapshot: LabSnapshot) -> None:
    analysis = resnet18_structure(snapshot.class_count)
    if analysis.final_in_features is None or analysis.final_out_features is None:
        st.error("This model has no final linear layer to describe.")
        return
    weights = analysis.final_in_features * analysis.final_out_features
    head = weights + analysis.final_out_features
    trainable, total = architecture_parameter_counts(snapshot.class_count, snapshot.mode.value)
    st.markdown(
        f"Final layer, read from this ResNet: **{analysis.final_in_features}** inputs, "
        f"**{analysis.final_out_features}** scores, **{head:,}** parameters "
        f"({analysis.final_in_features} × {analysis.final_out_features} weights "
        f"+ {analysis.final_out_features} biases)."
    )
    st.caption(
        f"Sidebar mode is {snapshot.mode.title}: {trainable:,} trainable of {total:,}, "
        f"for {snapshot.class_count} classes. Built-in shapes use 3 classes. "
        "An upload uses however many classes are on the form."
    )


def _softmax(_snapshot: LabSnapshot) -> None:
    columns = st.columns(3)
    scores = tuple(
        float(
            columns[index].slider(
                f"Score {index + 1}",
                min_value=-5.0,
                max_value=5.0,
                value=value,
                step=0.1,
                key=f"softmax-{index}",
            )
        )
        for index, value in enumerate((2.0, 0.5, -1.0))
    )
    _show(plot_softmax(scores))
    shares = softmax(scores)
    listed = ", ".join(f"{share:.1%}" for share in shares)
    st.caption(f"Shares: {listed}. Sum {sum(shares):.3f}.")


def _loss(_snapshot: LabSnapshot) -> None:
    _show(plot_cross_entropy())


def _descent(_snapshot: LabSnapshot) -> None:
    step = float(
        st.select_slider(
            "Toy step size",
            options=[0.05, 0.10, 0.25, 0.50, 1.00],
            value=0.10,
            key="toy-step",
        )
    )
    _show(plot_descent(step))
    st.caption(
        "The dot starts at weight −1. The bottom of the bowl is weight 2. "
        "This slider does not change the learning rate in the sidebar, and the "
        "update is plain gradient descent, not Adam."
    )


def _adam(_snapshot: LabSnapshot) -> None:
    beta1, beta2, decay = adam_step_defaults()
    st.caption(
        f"A stock Adam in this installation uses beta1 {beta1:g}, beta2 {beta2:g}, "
        f"and weight decay {decay:g}. The sidebar changes the learning rate and "
        "leaves the rest of Adam at those defaults."
    )


def _convolution(_snapshot: LabSnapshot) -> None:
    grid = grayscale(_teaching_image(), 28)
    limit = len(grid) - len(VERTICAL_EDGE)
    top = int(st.slider("Window row", min_value=0, max_value=limit, value=8, key="conv-row"))
    left = int(st.slider("Window column", min_value=0, max_value=limit, value=8, key="conv-col"))
    _show(plot_convolution(grid, top, left))
    st.caption(
        "A hand-built Sobel filter on one built-in drawing, reduced to a 28×28 "
        "luminance grid. The filter is not a weight from the network."
    )


def _residual(_snapshot: LabSnapshot) -> None:
    _show(plot_residual())


def _stages(snapshot: LabSnapshot) -> None:
    analysis = analysis_for_mode(snapshot.class_count, snapshot.mode, 1)
    shapes = dict(analysis.group_shapes)
    labels, values = _groups(analysis.group_parameters, shapes)
    _show(
        plot_bars(
            labels,
            values,
            xlabel="Parameters",
            title="Parameters in each part of this ResNet-18",
        )
    )
    mac_labels, mac_values = _groups(analysis.macs_by_group, shapes)
    _show(
        plot_bars(
            mac_labels,
            mac_values,
            xlabel="Multiply-adds for one image",
            title="Forward multiply-adds by part",
            color=VAL_COLOR,
        )
    )
    if analysis.stem_kernel is not None:
        st.caption(
            f"First convolution, read from the model: kernel {analysis.stem_kernel[0]}×"
            f"{analysis.stem_kernel[1]}, stride {analysis.stem_stride}, padding "
            f"{analysis.stem_padding}, {analysis.stem_in_channels} input channels, "
            f"{analysis.stem_out_channels} filters. One image is "
            f"{format_count(analysis.macs)} multiply-adds "
            f"({format_count(analysis.flops)} FLOPs, two per multiply-add)."
        )
    weight, caption = _filter_source(snapshot)
    _show(plot_filter_tiles(display_filters(weight, 8)))
    maps = conv1_feature_maps(weight, image_to_model_input(_teaching_image()))
    chosen = maps[varying_indexes(maps, 8)]
    _show(plot_feature_maps(chosen))
    st.caption(caption)


def _groups(
    pairs: Sequence[tuple[str, int]],
    shapes: dict[str, tuple[int, ...]],
) -> tuple[list[str], list[int]]:
    labels: list[str] = []
    values: list[int] = []
    for name, count in pairs:
        if count <= 0:
            continue
        labels.append(group_label(name, shapes.get(name)))
        values.append(count)
    return labels, values


def _filter_source(snapshot: LabSnapshot) -> tuple[torch.Tensor, str]:
    trained = snapshot.trained
    if trained is None or not hasattr(trained.model, "conv1"):
        return novel_conv1_weight(), (
            "No trained model yet. These are random first-layer filters from a seeded "
            "From Scratch network, before any training. Each filter is scaled on its own "
            "so the picture is visible; the network does not do that scaling. The "
            "feature maps are this layer applied to a built-in circle. Train in "
            "Pretrained mode and come back to see the ImageNet filters, which stay frozen."
        )
    weight = trained.model.conv1.weight.detach().float().cpu().clone()
    stale = ""
    if not _run_matches(snapshot):
        stale = (
            " The sidebar has changed since this run, so the filters belong to the previous one."
        )
    if trained.mode is LearningMode.TRANSFER:
        text = (
            "First-layer filters from your latest Pretrained run. That layer came from "
            "the ImageNet weights and this run did not update it. The feature maps are "
            "that layer applied to a built-in circle, so the picture stays comparable. "
            "Each filter is scaled on its own for display."
        )
    else:
        text = (
            "First-layer filters from your latest From Scratch run. They started random. "
            "The feature maps are that layer applied to a built-in circle. Each filter "
            "is scaled on its own for display."
        )
    return weight, text + stale


def _epoch_strip(snapshot: LabSnapshot) -> None:
    split = split_dataset(make_shape_dataset(), snapshot.val_percent / 100, snapshot.seed)
    try:
        plan = resolve_batching(len(split.train_images), snapshot.batch_size, batchnorm=True)
    except TrainingError as exc:
        st.error(str(exc))
        return
    _show(
        plot_epoch_strip(
            len(split.train_images),
            snapshot.batch_size,
            drop_last=plan.drop_last,
        )
    )
    extra = plan.note or "Every training image is in a batch of at least two."
    st.caption(
        f"Built-in shapes, seed {snapshot.seed}, holdout {snapshot.val_percent}%: "
        f"{len(split.train_images)} training images, {len(split.val_images)} validation. "
        f"{describe_split(split)}. {extra}"
    )


def _overfit(_snapshot: LabSnapshot) -> None:
    _show(plot_overfit_sketch())
    st.caption("Invented curves, to show the shape. The measured curves are in the training lab.")


def _modes(snapshot: LabSnapshot) -> None:
    counts = {
        mode: architecture_parameter_counts(snapshot.class_count, mode.value)
        for mode in (LearningMode.TRANSFER, LearningMode.NOVEL)
    }
    total = counts[LearningMode.NOVEL][1]
    labels = [mode.title for mode in counts]
    percents = [100.0 * trainable / total for trainable, _total in counts.values()]
    _show(
        plot_bars(
            labels,
            percents,
            xlabel="Percent of parameters that receive gradients",
            title=f"What is allowed to learn, {snapshot.class_count} classes",
        )
    )
    for mode, (trainable, overall) in counts.items():
        marker = "Sidebar" if mode is snapshot.mode else "The other mode"
        st.caption(f"{marker}, {mode.title}: {trainable:,} trainable of {overall:,}.")


def _batchnorm(_snapshot: LabSnapshot) -> None:
    state = torch.get_rng_state()
    try:
        momentum = float(nn.BatchNorm2d(1).momentum or 0.0)
    finally:
        torch.set_rng_state(state)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Pretrained**")
        st.write(
            "BatchNorm stays in evaluation. The stored ImageNet mean and variance "
            "are what every batch uses, and they are not updated."
        )
    with right, st.container(border=True):
        st.markdown("**From Scratch**")
        st.write(
            "BatchNorm trains with the batches. After each epoch the stored mean and "
            "variance are recomputed from the training images. That pass does not "
            "change the weights."
        )
    st.caption(
        f"PyTorch's BatchNorm momentum defaults to {momentum:g} in this installation. "
        "On a handful of images that default barely moves the stored averages, which "
        "is why From Scratch mode recomputes them."
    )


def _evaluation(snapshot: LabSnapshot) -> None:
    figure = plot_confusion(TOY_CONFUSION, TOY_NAMES)
    figure.axes[0].set_title("Reading practice — not a run")
    _show(figure)
    for line in confusion_reading(TOY_CONFUSION, TOY_NAMES):
        st.write(line)
    st.caption(
        "Those counts were chosen so the arithmetic is easy. They are not a result from the lab."
    )
    trained = snapshot.trained
    if trained is None:
        st.info("Train in the lab and your confusion matrix will appear here.")
        return
    if not _run_matches(snapshot):
        st.warning("The matrix below is the previous run. The images or settings have changed.")
    st.markdown("**Your latest run**")
    names = trained.class_names
    confusion = trained.result.confusion
    _show(plot_confusion(confusion, names))
    for line in confusion_reading(confusion, names):
        st.write(line)


def _hardware(snapshot: LabSnapshot) -> None:
    analysis = _cost(snapshot)
    st.markdown(
        f"**{format_count(analysis.macs)}** multiply-adds in one forward pass, "
        f"which is **{format_count(analysis.flops)}** FLOPs when each multiply-add "
        f"counts as two. Batch {analysis.batch}, {snapshot.class_count} classes, "
        f"{snapshot.mode.title}."
    )
    labels = [
        "Parameters",
        "Gradients",
        "Adam moments",
        "Buffers",
        "Forward outputs (parts list)",
    ]
    values = [
        analysis.parameter_bytes,
        analysis.gradient_bytes,
        analysis.adam_bytes,
        analysis.buffer_bytes,
        analysis.output_bytes_total,
    ]
    _show(plot_memory_parts(labels, values, parts_list=(False, False, False, False, True)))
    st.caption(
        "The blue bars are sizes of tensors that exist for the whole step. The orange "
        "bar adds up forward outputs that are not all stored at once."
    )
    kinds = ", ".join(
        f"{name} {format_bytes(size)}" for name, size in analysis.output_bytes_by_kind
    )
    st.caption(f"Forward outputs by layer type: {kinds}.")
    with st.popover("What these counts include"):
        for note in MEASURE_NOTES:
            st.write(note)


def _devices(snapshot: LabSnapshot) -> None:
    st.write(f"Training device in the sidebar: {snapshot.device_label}.")
    render_run_log()
    if any(item.peak_memory_bytes for item in run_log()):
        st.caption(
            "CUDA peak is the allocator's high-water mark on the training side of the "
            "epoch, including a From Scratch BatchNorm refresh and not the validation pass. "
            "CPU and MPS runs leave that cell empty."
        )


def render_verification(exported: Export) -> None:
    """Show the held-out comparison for the selected package."""
    if exported.verification is not None:
        result = exported.verification
        st.write(
            f"Against float32 PyTorch on {result.image_count} validation images: "
            f"top-1 agreement {result.top1_agreement:.1%}; "
            f"max absolute probability difference {result.max_abs_difference:.6g}."
        )
    if exported.verification_error is not None:
        st.error(f"Could not verify the Core ML model: {exported.verification_error}")


def _on_device(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    total = (
        trained.result.total_parameters
        if trained is not None
        else resnet18_structure(snapshot.class_count).total_parameters
    )
    st.write(
        f"{total:,} parameters: float32 weights take {format_bytes(total * 4)}; "
        f"float16 weights take {format_bytes(total * 2)}. "
        "Packages also contain metadata and other tensors."
    )
    if trained is None:
        st.info("Train a model to time inference. Export it in the lab to measure package size.")
        return
    if not _run_matches(snapshot):
        st.warning("These measurements use the previous run; the lab settings have changed.")
    precision = snapshot.precision
    backend = snapshot.inference_backend
    exports = st.session_state.get("coreml_exports", {})
    exported = exports.get((trained.signature, precision))
    if exported is not None:
        st.write(f"Measured {precision} package: {format_bytes(exported.size_bytes)}")
        render_verification(exported)
    else:
        st.info(f"Convert to Core ML in the lab to measure the {precision} package.")
    timings = st.session_state.setdefault("inference_timings", {})
    if backend is None:
        st.info("Select inference hardware in the sidebar to measure it.")
    else:
        coreml = backend in COMPUTE_UNITS
        label = INFERENCE_LABELS[backend]
        runtime = f"Core ML {backend}" if coreml else "PyTorch"
        st.write(f"Selected: {label} · {runtime}")
        if coreml and exported is None:
            st.info(f"Convert to Core ML in the lab to measure {label}.")
        elif st.button("Measure on-device inference"):
            try:
                with st.spinner("Measuring batch-one inference..."):
                    (timing,) = benchmark_export(
                        exported, trained.model, trained.val_images[0], backends=(backend,)
                    )
            except Exception as exc:
                st.error(f"Could not measure inference: {exc}")
            else:
                row_precision = precision if coreml else "float32"
                key = (trained.signature, backend, row_precision)
                timings.pop(key, None)
                timings[key] = (label, runtime, row_precision, timing)
    rows = [row for key, row in timings.items() if key[0] == trained.signature]
    if not rows:
        return
    table = {
        "Hardware": [label for label, _runtime, _precision, _timing in rows],
        "Runtime": [runtime for _label, runtime, _precision, _timing in rows],
        "Precision": [row_precision for _label, _runtime, row_precision, _timing in rows],
        "Median ms": [
            f"{timing.median_ms:.3f}" if timing.median_ms is not None else "Unavailable"
            for *_rest, timing in rows
        ],
    }
    if any(timing.error for *_rest, timing in rows):
        table["Error"] = [timing.error or "" for *_rest, timing in rows]
    st.table(table)
    st.caption(
        f"Batch 1, {WARMUP_RUNS} warmup runs, {MEASURE_RUNS} measured runs per row. "
        "One device runs on PyTorch; a combination runs on Core ML, which may use the "
        "selected units but chooses where each layer runs. More hardware is not always faster."
    )


def _cost(snapshot: LabSnapshot) -> Analysis:
    return analysis_for_mode(snapshot.class_count, snapshot.mode, snapshot.batch_size)


def _seconds(value: float) -> str:
    if value <= 0:
        return "—"
    if value < 10:
        return f"{value:.2f}"
    return f"{value:.1f}"


def _rate(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}"


VISUAL_RENDERERS = {
    "eye": _eye,
    "retina": _retina,
    "channels": _channels,
    "tensor": _tensor,
    "normalize": _normalize,
    "neuron": _neuron,
    "final_layer": _final_layer,
    "softmax": _softmax,
    "loss": _loss,
    "descent": _descent,
    "adam": _adam,
    "convolution": _convolution,
    "residual": _residual,
    "stages": _stages,
    "epoch_strip": _epoch_strip,
    "overfit": _overfit,
    "modes": _modes,
    "batchnorm": _batchnorm,
    "evaluation": _evaluation,
    "hardware": _hardware,
    "devices": _devices,
    "on_device": _on_device,
}


def renderers_cover_the_lessons() -> bool:
    """True when every diagram the curriculum names has a renderer."""
    return set(VISUAL_RENDERERS) == set(visual_names())
