"""Draw the curriculum. The independent training and testing lab stays in ui.py."""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Protocol

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
import torch
from matplotlib.figure import Figure
from PIL import Image

from image_classifier_lab import diagrams
from image_classifier_lab.coreml import (
    COMPUTE_UNITS,
    MEASURE_RUNS,
    WARMUP_RUNS,
    Export,
    Precision,
    benchmark_export,
    export_model,
)
from image_classifier_lab.curriculum import (
    SECTION_BY_KEY,
    SECTIONS,
    Block,
    Section,
    visual_names,
)
from image_classifier_lab.data import (
    LabeledImages,
    augmentation_demo_index,
    prepare_image,
    preview_augmentations,
    split_dataset,
)
from image_classifier_lab.demos import (
    TOY_CONFUSION,
    TOY_NAMES,
    VERTICAL_EDGE,
    convolve_at,
    interesting_crop,
    neuron,
    rearrange,
    recolor_shape,
    softmax,
)
from image_classifier_lab.errors import UserFacingError
from image_classifier_lab.examples import (
    BUILTIN_CLASS_SIZES,
    make_shape_dataset,
    make_shape_test_candidates,
    select_test_groups,
)
from image_classifier_lab.hardware import INFERENCE_LABELS
from image_classifier_lab.measure import RunRecord, analysis_for_mode, format_bytes
from image_classifier_lab.model import LearningMode, architecture_parameter_counts
from image_classifier_lab.observations import RunTrace, inspect_decision, observe
from image_classifier_lab.plots import plot_confusion
from image_classifier_lab.training import TrainResult, resolve_batching

DONE_KEY = "curriculum_done"
LESSON_KEY = "lesson"
LESSON_PARAM = "lesson"
LESSONS_ANCHOR = "lessons"
HEADING_JUMP_KEY_PREFIX = "heading-jump-"
_JUMP_KEY = "_lesson_jumps"
_JUMPED_KEY = "_lesson_jumped"


class TrainedRun(Protocol):
    """The fields of a finished run the lessons read. The lab owns the object."""

    model: torch.nn.Module
    class_names: tuple[str, ...]
    result: TrainResult
    device: str
    mode: LearningMode
    val_images: tuple[Image.Image, ...]
    image_fingerprints: frozenset[bytes]
    run_id: int


@dataclass(frozen=True)
class LabSnapshot:
    """The selected model and the newest two runs are independent of each other."""

    class_count: int
    source: str
    mode: LearningMode
    batch_size: int
    val_percent: int
    seed: int
    device_label: str
    device: str
    trained: TrainedRun | None
    inference_backend: str | None
    precision: Precision
    training_records: tuple[RunRecord, ...] = ()
    shapes: tuple[LabeledImages, ...] = ()
    trained_source: str | None = None
    latest_runs: tuple[RunTrace, ...] = ()


def render_curriculum(snapshot: LabSnapshot) -> None:
    """Only the selected lesson draws its illustrations."""
    st.subheader("Lessons", anchor=LESSONS_ANCHOR)
    explored = _explored()
    st.progress(len(explored) / len(SECTIONS))
    st.caption(f"{len(explored)} of {len(SECTIONS)} lessons explored.")
    section = SECTION_BY_KEY[_current_lesson()]
    st.segmented_control(
        "Lesson",
        options=list(SECTION_BY_KEY),
        format_func=lambda key: (
            f"Lesson {SECTION_BY_KEY[key].number}{' ✓' if key in explored else ''}"
        ),
        key=LESSON_KEY,
        on_change=_lesson_picked,
        label_visibility="collapsed",
    )
    with st.container(border=False, key="lesson-panel"):
        st.markdown(f"#### {section.title}")
        st.markdown(section.summary)
        with st.expander("Lesson material", expanded=False):
            _render_section(section, snapshot)
    _jump_to_lessons()


def _current_lesson() -> str:
    """A cleared picker keeps the last lesson; a new visit reads the URL."""
    chosen = st.session_state.get(LESSON_KEY)
    if chosen not in SECTION_BY_KEY:
        asked = st.query_params.get(LESSON_PARAM)
        chosen = asked if asked in SECTION_BY_KEY else SECTIONS[0].key
        st.session_state[LESSON_KEY] = chosen
    return str(chosen)


def _lesson_picked() -> None:
    chosen = st.session_state.get(LESSON_KEY)
    if chosen in SECTION_BY_KEY:
        st.query_params[LESSON_PARAM] = str(chosen)
        st.session_state[_JUMP_KEY] = st.session_state.get(_JUMP_KEY, 0) + 1


def jump_script(nonce: int, *, in_iframe: bool = False, anchor: str = LESSONS_ANCHOR) -> str:
    """Reveal a heading after navigating from farther down the page."""
    document = "window.parent.document" if in_iframe else "document"
    # A new script source makes the browser run it even on repeated jumps.
    return f"""<script>/* lesson jump {nonce} */
requestAnimationFrame(() => {{
    const heading = {document}.getElementById({anchor!r});
    if (heading && heading.getBoundingClientRect().top < 0) {{
        heading.scrollIntoView({{behavior: "smooth", block: "start"}});
    }}
}});
</script>"""


def _jump_to_lessons() -> None:
    requested = st.session_state.get(_JUMP_KEY, 0)
    if requested == st.session_state.get(_JUMPED_KEY, 0):
        return
    st.session_state[_JUMPED_KEY] = requested
    scroll_to_heading(LESSONS_ANCHOR, requested)


def scroll_to_heading(anchor: str, nonce: int) -> None:
    # The keyed container is styled out of the layout, so the script leaving on
    # the next rerun doesn't pull the sections below it upward.
    with st.container(key=f"{HEADING_JUMP_KEY_PREFIX}{anchor}"):
        if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
            st.html(jump_script(nonce, anchor=anchor), unsafe_allow_javascript=True)
        else:
            components.html(jump_script(nonce, in_iframe=True, anchor=anchor), height=0)


def _explored() -> set[str]:
    # Streamlit discards the previous lesson's checkbox when it leaves the screen.
    explored: set[str] = st.session_state.setdefault(DONE_KEY, set())
    explored.intersection_update(SECTION_BY_KEY)
    return explored


def _mark_explored(key: str) -> None:
    if st.session_state[f"done-{key}"]:
        _explored().add(key)
    else:
        _explored().discard(key)


def _render_section(section: Section, snapshot: LabSnapshot) -> None:
    for block in section.blocks:
        _render_block(block, snapshot)
    _render_block(section.investigation, snapshot, prefix="In the lab · ")
    st.divider()
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.checkbox(
            "Mark explored",
            key=f"done-{section.key}",
            value=section.key in _explored(),
            on_change=_mark_explored,
            args=(section.key,),
        )


def _render_block(block: Block, snapshot: LabSnapshot, *, prefix: str = "") -> None:
    st.markdown(f"##### {prefix}{block.heading}")
    for paragraph in block.paragraphs:
        st.markdown(paragraph)
    if block.visual:
        try:
            VISUAL_RENDERERS[block.visual](snapshot)
        except UserFacingError as exc:
            st.error(str(exc))


def _show(figure: Figure, description: str) -> None:
    width = round(figure.get_figwidth() * figure.dpi)
    try:
        if "alt" in inspect.signature(st.pyplot).parameters:
            st.pyplot(figure, width=width, alt=description)
        else:
            st.pyplot(figure, width=width)
    finally:
        plt.close(figure)
    st.caption(description)


def _picture(image: Image.Image, caption: str, description: str) -> None:
    if "alt" in inspect.signature(st.image).parameters:
        st.image(image, width=160, caption=caption, alt=description)
    else:
        st.image(image, width=160, caption=caption)


def _light(_snapshot: LabSnapshot) -> None:
    places = ("Top", "Middle", "Bottom")
    spot = st.radio("Bright spot on the card", places, horizontal=True, key="light-spot")
    position = places.index(spot)
    counts = [2, 2, 2]
    counts[2 - position] = 7
    _show(
        diagrams.plot_light(position, counts),
        f"Illustration, not a recording. The spot lands at the {places[2 - position].lower()} "
        f"of the retina. From top to bottom: {counts[0]}, {counts[1]} and {counts[2]} pulses. "
        f"Total: {sum(counts)}.",
    )


def _tiles(_snapshot: LabSnapshot) -> None:
    swaps = st.slider("Pairs of squares to trade", 0, 4, 0, key="tile-swaps")
    display = st.radio("Show the grid as", ("Shades", "Numbers"), horizontal=True, key="tile-view")
    cells = rearrange(swaps)
    rows = [" ".join(str(v) for v in cells[i : i + 3]) for i in (0, 3, 6)]
    shape = "The X is now a plus sign." if swaps == 4 else "The first grid is an X."
    _show(
        diagrams.plot_tiles(cells, display == "Numbers"),
        f"{shape} Five dark squares and four light ones. The rows now read: {' / '.join(rows)}.",
    )


def _pixels(snapshot: LabSnapshot) -> None:
    if not snapshot.shapes:
        return
    # The last drawing is in the thumbnail strip at every class size.
    drawings = {group.label: group.images[-1] for group in snapshot.shapes}
    choice = st.radio("Drawing from Training", list(drawings), horizontal=True, key="pixel-shape")
    image = prepare_image(drawings[choice])
    patch, origin = interesting_crop(image, 8)
    index = st.slider("Pixel in the little box", 1, 64, 1, key="pixel-index") - 1
    row, col = divmod(index, 8)
    red, green, blue = patch[row][col]
    names = ["Red", "Green", "Blue"]
    channels = st.multiselect("Colors to put back together", names, default=names, key="pixel-rgb")
    showing = ", ".join(channels) or "no channels (black)"
    changed = " The missing colors are set to zero in the copy." if len(channels) < 3 else ""
    _show(
        diagrams.plot_pixel(image, origin, index, channels),
        f"Last {choice} in the strip. Row {origin[0] + row + 1}, column {origin[1] + col + 1}: "
        f"red {red}, green {green}, blue {blue}, before the lab rescales the numbers. "
        f"Showing {showing}.{changed}",
    )


def _messages(_snapshot: LabSnapshot) -> None:
    first = st.slider("Pulses in the first message", 0, 7, 3, key="pulses")
    response = first + 2 - 1
    _show(
        diagrams.plot_messages((first, 2, 1), response),
        f"First message: {first} pulses. Second: 2. Third: 1, holding the cell back. "
        f"The cell sends {response} in this sketch. Real cells don't simply count and subtract.",
    )


def _influence(_snapshot: LabSnapshot) -> None:
    weight = st.slider("Weight of the middle input", -2, 2, 1, key="middle-weight")
    inputs = (3, 2, 1)
    weights = (1, weight, -1)
    parts, total = neuron(inputs, weights, 0)
    _show(
        diagrams.plot_neuron(inputs, weights, 0),
        f"Inputs: 3, 2 and 1. The middle input contributes 2 × {weight} = {parts[1]:g}. "
        f"The first adds 3 and the last takes away 1. Score: {total:g}.",
    )


def _saved_picture(trained: TrainedRun, key: str) -> tuple[Image.Image, str]:
    pictures = trained.val_images
    number = 1
    if len(pictures) > 1:
        number = st.slider(
            "Picture set aside during training", 1, len(pictures), 1, key=f"{key}-{trained.run_id}"
        )
    # split_dataset keeps the pictures in class order. Each row counts one class.
    ends = accumulate(sum(row) for row in trained.result.confusion)
    label = next(name for name, end in zip(trained.class_names, ends, strict=True) if number <= end)
    return prepare_image(pictures[number - 1]), label


def _decision(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None or not trained.val_images:
        return
    image, label = _saved_picture(trained, "decision-image")
    decision = inspect_decision(trained.model, image)
    names = trained.class_names
    winner = names[decision.winner]
    _picture(image, f"Labeled {label} · Run {trained.run_id} chose {winner}", f"Picture of {label}")
    direction = "added to" if decision.contribution >= 0 else "taken from"
    st.write(
        f"On this picture, connection {decision.connection + 1} had the biggest effect on "
        f"the score for {winner}: {abs(decision.contribution):.3f} {direction} the score."
    )
    percent = st.slider("Strength to keep (%)", 0, 100, 100, key="strength")
    changed = decision.with_strength(percent / 100)
    st.table(
        {
            "Name": names,
            "Original score": [f"{value:.3f}" for value in decision.scores],
            f"At {percent}% strength": [f"{value:.3f}" for value in changed],
        }
    )
    st.caption(f"Original choice: {winner}. With this change: {names[int(changed.argmax())]}.")


def _drawings(snapshot: LabSnapshot) -> Sequence[LabeledImages]:
    return snapshot.shapes or make_shape_dataset(BUILTIN_CLASS_SIZES["Small"])


def _window(snapshot: LabSnapshot) -> None:
    image = _drawings(snapshot)[0].images[0]
    center = st.slider("Move the opening across the card (%)", 0, 100, 25, key="window-center")
    width = st.slider("Width of the opening (%)", 4, 100, 16, key="window-size")
    size = round(image.width * width / 100)
    left = min(image.width - size, max(0, round(image.width * center / 100) - size // 2))
    top = (image.height - size) // 2
    box = (left, top, left + size, top + size)
    if width == 100:
        detail = "Now the whole circle is visible."
    else:
        colors = image.crop(box).getcolors()
        detail = "An edge crosses the opening." if colors and len(colors) > 1 else "Just one shade."
    _show(diagrams.plot_window(image, box), f"{size} pixels across. {detail}")


def _edge(_snapshot: LabSnapshot) -> None:
    direction = st.radio("Edge", ("Upright", "Sideways"), horizontal=True, key="edge-direction")
    left = st.slider("Move the window from left to right", 0, 9, 4, key="edge-position")
    grid = [
        [255 if (col if direction == "Upright" else row) >= 6 else 0 for col in range(12)]
        for row in range(12)
    ]
    response = convolve_at(grid, VERTICAL_EDGE, 4, left)
    _show(
        diagrams.plot_edge(grid, 4, left),
        f"Hand-built filter. At the ring: {'a strong response' if response else 'no response'}. "
        "Dark marks show where the right side is brighter than the left.",
    )


def _map_location(response: torch.Tensor) -> str:
    if response.max() == response.min():
        return "the same response everywhere"
    height, width = response.shape
    y, x = divmod(int(response.argmax()), width)
    row = ("top", "", "bottom")[3 * y // height]
    col = ("left", "", "right")[3 * x // width]
    where = f"{row} {col}".strip() or "center"
    return f"brightest near the {where}"


def _layers(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None or not trained.val_images:
        return
    image, label = _saved_picture(trained, "layer-image")
    _, maps = observe(trained.model, image, "conv1", "layer2")
    first = st.slider("Early filter", 1, len(maps["conv1"]), 1, key="early-filter") - 1
    later = st.slider("Map in a later layer", 1, len(maps["layer2"]), 1, key="later-map") - 1
    weights = trained.model.conv1.weight.detach()[first].cpu()
    early_map = maps["conv1"][first]
    later_map = maps["layer2"][later]
    _show(
        diagrams.plot_layers(image, weights, early_map, later_map),
        f"Run {trained.run_id} ({trained.mode.title}), picture labeled {label}. "
        f"Early filter {first + 1}: "
        f"{_map_location(early_map)}. Later map {later + 1}: {_map_location(later_map)}. "
        "The later layer combines many maps. Brightness is scaled separately in each picture.",
    )


def _throws(_snapshot: LabSnapshot) -> None:
    choices = {"A quarter": 0.25, "The full miss": 1.0, "Twice the miss": 2.0}
    choice = st.radio(
        "How much of the miss to correct", list(choices), horizontal=True, key="throw"
    )
    landings = [4.0]
    for _ in range(4):
        last = landings[-1]
        landings.append(last + (10 - last) * choices[choice])
    distances = ", ".join(f"{distance:.1f}" for distance in landings)
    _show(diagrams.plot_throws(landings), f"Illustration. Basket at 10 steps. Throws: {distances}.")


def _pass(snapshot: LabSnapshot) -> None:
    split = split_dataset(_drawings(snapshot), snapshot.val_percent / 100, snapshot.seed)
    count = len(split.train_images)
    plan = resolve_batching(count, snapshot.batch_size, batchnorm=True)
    kept = count - int(plan.drop_last)
    batches = math.ceil(kept / plan.batch_size)
    step = st.slider("Group in this pass", 1, batches, 1, key="batch-step") if batches > 1 else 1
    order = list(range(count))
    random.Random(snapshot.seed).shuffle(order)
    start = (step - 1) * plan.batch_size
    batch = order[start : min(kept, start + plan.batch_size)]
    shown = [(split.train_images[i], split.class_names[split.train_labels[i]]) for i in batch[:4]]
    labels = ", ".join(label for _, label in shown)
    note = " One extra drawing sits out rather than form a group of one." if plan.drop_last else ""
    _show(
        diagrams.plot_batch(shown, split.val_images[0]),
        f"Example order. Group {step} of {batches}: {len(batch)} pictures, then one adjustment. "
        f"Shown: {labels}. {kept} used this pass, {len(split.val_images)} set aside "
        f"for validation.{note}",
    )


def _curves(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None:
        return
    history = trained.result.history
    st.write(f"Run {trained.run_id} · Average loss for each pass")
    st.table(
        {
            "Pass": [row.epoch for row in history],
            "Training": [f"{row.train_loss:.3f}" for row in history],
            "Validation": [f"{row.val_loss:.3f}" for row in history],
        }
    )


def _views(snapshot: LabSnapshot) -> None:
    drawings = _drawings(snapshot)[2].images
    index = augmentation_demo_index(drawings)
    image = drawings[index]
    view = st.slider("View of the same triangle", 1, 6, 1, key="triangle-view")
    changed = preview_augmentations(image, 6, snapshot.seed)[view - 1]
    others = [i for i in range(len(drawings)) if i != index]
    other = others[(view - 1) % len(others)]
    _show(
        diagrams.plot_views(image, changed, drawings[other]),
        f"Drawing {index + 1}, a flip or turn of that same drawing, and a separate "
        f"drawing (number {other + 1}). All three triangles are green.",
    )


def _holdout(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None:
        return
    matrix = trained.result.confusion
    correct = sum(row[i] for i, row in enumerate(matrix))
    total = sum(sum(row) for row in matrix)
    st.write(
        f"Run {trained.run_id} got {correct} of {total} validation pictures right "
        f"({correct / total:.1%}). The fresh pictures in Testing have their own score."
    )


def _color(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None or snapshot.trained_source != "shapes":
        return
    groups = select_test_groups(
        make_shape_test_candidates(4), trained.image_fingerprints, images_per_class=1
    )
    if not all(group.images for group in groups):
        st.error("No unused drawing is available for this comparison.")
        return
    labels = [group.label for group in groups]
    shape = st.radio("Drawing to try", labels, horizontal=True, key="recolor")
    index = labels.index(shape)
    original = groups[index].images[0]
    next_index = (index + 1) % len(groups)
    changed = recolor_shape(original, groups[next_index].images[0])
    colors = ("red", "blue", "green")
    st.write(f"Run {trained.run_id} · Same {shape}, different colors")
    for column, drawing, color in zip(
        st.columns(2), (original, changed), (colors[index], colors[next_index]), strict=True
    ):
        scores, _ = observe(trained.model, drawing)
        with column:
            _picture(drawing, f"{color.capitalize()} {shape}", f"A {color} {shape} on light gray")
            st.write(f"Choice: **{trained.class_names[int(scores.argmax())]}**")
            st.caption(
                "Scores: "
                + ", ".join(
                    f"{label} {score:.2f}"
                    for label, score in zip(trained.class_names, scores, strict=True)
                )
            )


def _sightings(_snapshot: LabSnapshot) -> None:
    moments = ("Childhood", "Years later", "A friend's tip")
    choice = st.radio("Follow the sightings", moments, horizontal=True, key="bird-story")
    stage = moments.index(choice)
    _show(
        diagrams.plot_sightings(stage),
        (
            "One bird sits on a branch. Another has its wings out. Both have beaks and tails.",
            "Two brown birds perch side by side. Their outlines are almost identical.",
            "The new visitor has a pale stripe just above its eye.",
        )[stage],
    )


def _modes(_snapshot: LabSnapshot) -> None:
    counts = {mode: architecture_parameter_counts(3, mode.value) for mode in LearningMode}
    adjustable, total = counts[LearningMode.TRANSFER]
    _show(
        diagrams.plot_modes(),
        f"For three names, both networks use {total:,} numbers called parameters. "
        f"Pretrained adjusts {adjustable:,} of them. From Scratch can adjust all "
        f"{counts[LearningMode.NOVEL][0]:,}. The boxes aren't drawn to scale.",
    )


def _latest(snapshot: LabSnapshot) -> None:
    runs = snapshot.latest_runs[:2]
    if len(runs) < 2:
        return
    _show(
        diagrams.plot_latest(runs),
        "Each point marks the end of a pass. The clock adds up training and validation "
        "time only, so the whole wait can be longer.",
    )
    passes = max(len(run.history) for run in runs)
    rows = {"Pass": [str(i + 1) for i in range(passes)]}
    for run in runs:
        rows[run.label] = [
            f"{seconds:.2f} s · {row.val_accuracy:.1%}"
            for seconds, row in zip(run.seconds, run.history, strict=True)
        ] + ["—"] * (passes - len(run.history))
    st.table(rows)


def _shares(_snapshot: LabSnapshot) -> None:
    scores = tuple(
        column.slider(name, -5.0, 5.0, initial, 0.1, key=f"softmax-{index}")
        for index, (column, name, initial) in enumerate(
            zip(st.columns(3), TOY_NAMES, (2.0, 0.5, -1.0), strict=True)
        )
    )
    shares = softmax(scores)
    listed = ", ".join(f"{name} {share:.1%}" for name, share in zip(TOY_NAMES, shares, strict=True))
    _show(diagrams.plot_softmax(scores), f"Made-up scores. The three shares are: {listed}.")


def _mistakes(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None:
        names, matrix = TOY_NAMES, TOY_CONFUSION
        title = "Example only · made-up results"
    else:
        names, matrix = trained.class_names, trained.result.confusion
        title = f"Run {trained.run_id} · Validation"
    label = st.selectbox("Read a row", names, key="matrix-row")
    index = names.index(label)
    row = matrix[index]
    figure = plot_confusion(matrix, names)
    figure.axes[0].set_title(title)
    figure.axes[0].axhspan(index - 0.5, index + 0.5, fill=False, edgecolor="#17202A", lw=2)
    total = sum(row)
    mistakes = ", ".join(
        f"{count} called {name}"
        for count, name in zip(row, names, strict=True)
        if count and name != label
    )
    reading = f"{row[index]} of {total} correct ({row[index] / total:.0%}). "
    reading += f"Mix-ups: {mistakes}." if mistakes else "No mistakes in this row."
    _show(figure, f"{title}. Pictures labeled {label}: {reading}")


def _memory(snapshot: LabSnapshot) -> None:
    analysis = analysis_for_mode(snapshot.class_count, snapshot.mode, snapshot.batch_size)
    weights, outputs = analysis.parameter_bytes, analysis.output_bytes_total
    _show(
        diagrams.plot_memory_parts(weights, outputs),
        f"Batch of {analysis.batch}. Weights: {weights / 1024**2:.1f} MiB. "
        f"Results from the layers: {outputs / 1024**2:.1f} MiB in all. "
        "They aren't all kept at once, so this isn't a reading of peak memory.",
    )


def timing_columns(records: Sequence[RunRecord]) -> dict[str, Sequence[str | int | float]]:
    timing: dict[str, Sequence[str | int | float]] = {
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
    return timing


def _timing(snapshot: LabSnapshot) -> None:
    if not snapshot.training_records:
        return
    st.table(timing_columns(snapshot.training_records))
    st.caption(
        "Newest run first. Train and Val give the average seconds for one training "
        "and one validation pass. Images/s counts training pictures per second."
    )
    if any(item.peak_memory_bytes for item in snapshot.training_records):
        st.caption("CUDA peak is memory measured during training on an NVIDIA GPU.")


def _render_verification(exported: Export) -> None:
    if exported.verification is not None:
        result = exported.verification
        st.write(
            f"Compared with float32 PyTorch on {result.image_count} validation pictures: "
            f"{result.top1_agreement:.1%} got the same name. "
            f"The largest change in a share was {result.max_abs_difference:.6g}."
        )
    if exported.verification_error is not None:
        st.error(f"Could not verify the Core ML model: {exported.verification_error}")


def _prepare_coreml(trained: TrainedRun, precision: Precision) -> Export | None:
    try:
        with st.spinner("Preparing the Core ML model..."):
            return export_model(trained.model, trained.class_names, trained.val_images, precision)
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        st.error(f"Could not convert the model to Core ML: {exc}")
        return None


def _on_device(snapshot: LabSnapshot) -> None:
    trained = snapshot.trained
    if trained is None:
        return
    total = trained.result.total_parameters
    st.write(
        f"Run {trained.run_id}. The weights alone take {format_bytes(total * 4)} at float32 "
        f"and {format_bytes(total * 2)} at float16. A package holds more than the weights."
    )
    precision = snapshot.precision
    backend = snapshot.inference_backend
    coreml = backend in COMPUTE_UNITS
    compare = st.button("Compare Core ML precision")
    measure = False
    if backend is None:
        st.info("Select inference hardware in the sidebar to measure it.")
    else:
        label = INFERENCE_LABELS[backend]
        runtime = f"Core ML {backend}" if coreml else "PyTorch"
        st.write(f"Selected: {label} · {runtime}")
        measure = st.button("Measure on-device inference")

    exports = st.session_state.setdefault("coreml_exports", {})
    export_key = (trained.run_id, precision)
    exported = exports.get(export_key)
    if exported is None and (compare or (measure and coreml)):
        exported = _prepare_coreml(trained, precision)
        if exported is not None:
            exports[export_key] = exported
    if exported is not None:
        st.write(f"Measured {precision} package: {format_bytes(exported.size_bytes)}")
        _render_verification(exported)

    timings = st.session_state.setdefault("inference_timings", {})
    if backend is not None and measure and (not coreml or exported is not None):
        label = INFERENCE_LABELS[backend]
        runtime = f"Core ML {backend}" if coreml else "PyTorch"
        try:
            with st.spinner("Measuring on-device inference..."):
                (timing,) = benchmark_export(
                    exported if coreml else None,
                    trained.model,
                    trained.val_images[0],
                    backends=(backend,),
                )
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(f"Could not measure inference: {exc}")
        else:
            row_precision = precision if coreml else "float32"
            key = (trained.run_id, backend, row_precision)
            timings.pop(key, None)
            timings[key] = (label, runtime, row_precision, timing)
    rows = [row for key, row in timings.items() if key[0] == trained.run_id]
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
        f"One picture, {WARMUP_RUNS} warmup runs, then {MEASURE_RUNS} timed runs per row. "
        "Median ms is the middle time in milliseconds."
    )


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
    "light": _light,
    "tiles": _tiles,
    "pixels": _pixels,
    "messages": _messages,
    "influence": _influence,
    "decision": _decision,
    "window": _window,
    "edge": _edge,
    "layers": _layers,
    "throws": _throws,
    "pass": _pass,
    "curves": _curves,
    "views": _views,
    "holdout": _holdout,
    "color": _color,
    "sightings": _sightings,
    "modes": _modes,
    "latest": _latest,
    "shares": _shares,
    "mistakes": _mistakes,
    "memory": _memory,
    "timing": _timing,
    "on_device": _on_device,
}


def renderers_cover_the_lessons() -> bool:
    return set(VISUAL_RENDERERS) == set(visual_names())
