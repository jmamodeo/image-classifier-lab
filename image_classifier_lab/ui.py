"""Streamlit interface for Lessons in AI from an Image Classifier."""

from __future__ import annotations

import html
import inspect
import urllib.error
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib.pyplot as plt
import streamlit as st
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageOps

from image_classifier_lab.coreml import Precision
from image_classifier_lab.data import (
    MAX_CLASSES,
    MIN_CLASSES,
    MIN_IMAGES_PER_CLASS,
    LabeledImages,
    SplitData,
    image_to_model_input,
    open_uploaded_file,
    split_dataset,
)
from image_classifier_lab.errors import DatasetError, TrainingError, UserFacingError
from image_classifier_lab.examples import (
    EXAMPLE_IMAGES_PER_CLASS,
    PUBLIC_IMAGES_PER_CLASS,
    make_cifar_dataset,
    make_shape_dataset,
)
from image_classifier_lab.explanations import CONCEPTS
from image_classifier_lab.hardware import detect_hardware, inference_configuration
from image_classifier_lab.hardware_download import render_hardware_download
from image_classifier_lab.lesson_ui import (
    LESSONS_ANCHOR,
    LabSnapshot,
    render_curriculum,
    timing_columns,
    training_columns,
)
from image_classifier_lab.measure import RunRecord, make_run_record
from image_classifier_lab.model import LearningMode
from image_classifier_lab.plots import plot_confusion, plot_history, plot_probabilities
from image_classifier_lab.training import (
    DEFAULT_AUGMENT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_SEED,
    DEFAULT_SHUFFLE,
    DEFAULT_VAL_PERCENT,
    LEARNING_RATES,
    MAX_BATCH_SIZE,
    MAX_EPOCHS,
    MIN_BATCH_SIZE,
    TrainResult,
    predict_probabilities,
    resolve_batching,
    train_classifier,
)

THUMBNAIL_LIMIT = 10
THUMBNAIL_PIXELS = 128
THUMBNAIL_WIDTH = 60
TEST_PREVIEW_WIDTH = 240
CARD_COLUMNS = (2, 3)
RESULT_TABS = ("Training curves", "Confusion matrix", "Per-class accuracy")
TRAINING_RUNS_KEY = "training_runs"
TESTING_RUNS_KEY = "testing_runs"
TRAINING_ANCHOR = "training"
TESTING_ANCHOR = "testing"
_RUN_LIMIT = 8
UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
SOURCE_LABELS = {
    "shapes": "Built-in shapes",
    "public": "Built-in images",
    "upload": "Upload images",
}
_DOWNLOAD_MESSAGE = (
    "Could not download the ImageNet weights for transfer mode. Check the network "
    "connection, or switch to From Scratch mode, which starts from random weights and does "
    "not download anything."
)


@dataclass(frozen=True)
class Settings:
    """The controls that define one training run."""

    device_label: str
    device: str
    mode: LearningMode
    learning_rate: float
    batch_size: int
    epochs: int
    val_percent: int
    shuffle: bool
    augment: bool
    seed: int
    inference_backend: str | None
    precision: Precision

    @property
    def val_fraction(self) -> float:
        return self.val_percent / 100


@dataclass
class Artifact:
    """A finished run, kept in session state so prediction does not retrain."""

    model: torch.nn.Module
    class_names: tuple[str, ...]
    result: TrainResult
    device: str
    mode: LearningMode
    val_images: tuple[Image.Image, ...]
    run_id: int
    record: RunRecord


@dataclass(frozen=True)
class TestingRun:
    run_id: int
    training_run_id: int
    filename: str
    image: Image.Image
    class_names: tuple[str, ...]
    probabilities: tuple[float, ...]

    @property
    def winner(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)


APP_TITLE = "Lessons in AI from an Image Classifier"
WELCOME_TITLE = "Welcome to Image Classifier Lab"
# A class card's header row: its Remove button sits in a column sized to fit the label.
_CARD_HEADER = (
    '[class*="st-key-class_card_"] [data-testid="stHorizontalBlock"]:has([class*="st-key-remove_"])'
)
# Keyed containers get an ``st-key-`` class for styling the workspace cards.
_STYLES = f"""
<style>
h1#welcome-to-image-classifier-lab {{
    font-family: Georgia, serif;
    font-style: italic;
    font-weight: 700;
}}
.st-key-hardware-backward,
.st-key-hardware-forward,
.st-key-hardware-precision {{
    gap: 0.4rem;
}}
.st-key-hardware-backward [data-testid="stWidgetLabel"] p,
.st-key-inference-device [data-testid="stWidgetLabel"] p,
.st-key-hardware-precision [data-testid="stWidgetLabel"] p {{
    font-size: 1rem;
    font-weight: 600;
    line-height: 1.6;
}}
.st-key-hardware-backward [role="radiogroup"],
.st-key-inference-device [role="radiogroup"] {{
    min-height: 0;
}}
.st-key-hardware-forward,
.st-key-hardware-precision {{
    padding-top: 0.75rem;
    border-top: 1px solid rgba(23, 32, 42, 0.12);
}}
.st-key-hardware-training-gpu,
.st-key-hardware-inference-gpu-unavailable {{
    margin-top: -0.4rem;
}}
.st-key-sidebar-training-options > [data-testid="stElementContainer"],
.st-key-sidebar-training-options [data-testid="stCheckbox"],
.st-key-sidebar-training-options [data-testid="stCheckbox"] > label {{
    width: 100%;
}}
.st-key-sidebar-training-options [data-testid="stCheckbox"] [data-testid="stWidgetLabel"] {{
    flex: 1;
    min-width: 0;
}}
.st-key-sidebar-training-options [data-testid="stWidgetLabel"] > span:last-child {{
    margin-left: auto;
}}
.st-key-training-card,
.st-key-testing-card {{
    gap: 0;
    margin-top: 0.75rem;
    border: 1px solid rgba(23, 32, 42, 0.14);
    border-radius: 14px;
    box-shadow: 0 1px 2px rgba(23, 32, 42, 0.05), 0 22px 48px -22px rgba(23, 32, 42, 0.35);
}}
.st-key-training-card [data-testid="stHtml"] h4,
.st-key-testing-card [data-testid="stHtml"] h4 {{
    font-size: 1.125rem;
    font-weight: 600;
}}
.st-key-app-toolbar,
.st-key-app-data,
.st-key-app-train,
.st-key-app-results,
.st-key-training-history,
.st-key-testing-images,
.st-key-testing-history,
.st-key-testing-results {{
    padding: 1rem 1.25rem 1.15rem;
    border-top: 1px solid rgba(23, 32, 42, 0.09);
}}
.st-key-app-toolbar {{
    padding-top: 0.8rem;
    padding-bottom: 0.8rem;
    border-top: none;
    border-radius: 13px 13px 0 0;
    background: rgba(23, 32, 42, 0.03);
}}
.st-key-testing-images {{
    border-top: none;
}}
.ic-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
}}
.ic-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    opacity: 0.62;
}}
.ic-meta {{
    font-size: 0.8rem;
    opacity: 0.62;
}}
.ic-empty {{
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: {THUMBNAIL_WIDTH}px;
    border: 1.5px dashed rgba(23, 32, 42, 0.2);
    border-radius: 8px;
    font-size: 0.8rem;
    opacity: 0.7;
}}
.st-key-source [role="radiogroup"] {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 2px;
    padding: 3px;
    border-radius: 10px;
    background: rgba(23, 32, 42, 0.08);
}}
.st-key-source [role="radiogroup"] label {{
    margin: 0;
    padding: 0.3rem 0.95rem;
    border-radius: 8px;
    cursor: pointer;
}}
/* The radio dot: the label's first div in older Streamlit, nested a level deeper in newer. */
.st-key-source [role="radiogroup"] label > div:first-child,
.st-key-source [role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {{
    display: none;
}}
.st-key-source [role="radiogroup"] label:has(input:checked) {{
    background: #ffffff;
    box-shadow: 0 1px 3px rgba(23, 32, 42, 0.16);
}}
.st-key-source [role="radiogroup"] label:has(input:checked) p {{
    color: #1f4e79;
    font-weight: 600;
}}
.st-key-source [role="radiogroup"] label:has(input:focus-visible) {{
    outline: 2px solid #1f4e79;
    outline-offset: 1px;
}}
.st-key-app-data img {{
    border-radius: 6px;
}}
[class*="st-key-class_card_"] [data-testid="stFileUploaderDropzoneInstructions"] {{
    display: none;
}}
[class*="st-key-remove_"] [data-testid="stButton"],
.st-key-train_model [data-testid="stButton"] {{
    display: flex;
    justify-content: flex-end;
}}
/* Newer Streamlit shrinks a button's container to fit it, so push the container right too. */
[class*="st-key-remove_"],
.st-key-train_model {{
    margin-left: auto;
}}
/* A proportional column squeezes the train button's label; give it a fixed width instead. */
@media (min-width: 641px) {{
    .st-key-app-train [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child,
    {_CARD_HEADER} > [data-testid="stColumn"]:first-child {{
        flex: 1 1 0;
        min-width: 0;
    }}
    .st-key-app-train [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
        flex: 0 0 9.5rem;
        width: 9.5rem;
    }}
    {_CARD_HEADER} > [data-testid="stColumn"]:last-child {{
        flex: 0 0 auto;
        width: auto;
    }}
}}
.st-key-prediction-result strong {{
    font-size: 1.5rem;
}}
/* Metric tiles are narrow inside the frame: wrap labels instead of truncating them. */
.st-key-app-results [data-testid="stMetricLabel"] {{
    min-height: 2.5em;
    align-items: flex-start;
}}
.st-key-app-results [data-testid="stMetricLabel"] * {{
    overflow: visible;
    white-space: normal;
    text-overflow: clip;
    line-height: 1.25;
}}
.st-key-app-results [data-testid="stMetricValue"] {{
    font-size: 1.65rem;
    font-weight: 600;
}}
/* Older Streamlit prints the table's row numbers; newer versions already hide them. */
.st-key-app-results [data-testid="stTableStyledTable"] thead th.blank,
.st-key-app-results [data-testid="stTableStyledTable"] tbody th {{
    display: none;
}}
</style>
"""


def main() -> None:
    """Run the app. Use ``streamlit run main.py``."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _ensure_state()
    settings = _sidebar()
    st.markdown(_STYLES, unsafe_allow_html=True)
    st.title(WELCOME_TITLE)
    st.caption(
        "Learn how an image classifier works in eight short lessons (CC\u00a0BY\u00a04.0), "
        "then train, test, and export one of your own (MIT)."
    )
    lesson_slot = st.container()
    snapshot = _render_workspace(settings)
    with lesson_slot:
        render_curriculum(snapshot)


def _render_workspace(settings: Settings) -> LabSnapshot:
    """Render both cards and pass the selected training run to the lessons."""
    st.subheader("Training", anchor=TRAINING_ANCHOR)
    st.caption("Pick training images, then train ResNet-18 with the sidebar settings.")
    runs: tuple[Artifact, ...] = st.session_state.get(TRAINING_RUNS_KEY, ())
    with st.container(key="training-card"):
        with _section("app-toolbar"):
            _card_heading("training-images", "Images")
            source = _source_picker()
        with _section("app-data"):
            groups = _render_training_data(source)

        class_count = len(groups) if groups is not None else _slot_count(source)
        split: SplitData | None = None
        problem: tuple[str, str] | None = None
        if groups is not None:
            split, problem = _try_split(groups, settings)
        if split is not None:
            try:
                resolve_batching(len(split.train_images), settings.batch_size, batchnorm=True)
            except TrainingError as exc:
                problem = ("error", str(exc))
                split = None

        with _section("app-train"):
            status, action = st.columns((3, 1), vertical_alignment="center")
            with status:
                _render_train_status(groups, split, problem)
            with action:
                clicked = st.button(
                    "Train model",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=split is None,
                    key="train_model",
                )
            if clicked and split is not None:
                run_id = runs[0].run_id + 1 if runs else 1
                artifact = _run_training(split, settings, run_id)
                if artifact is not None:
                    runs = (artifact, *runs)[:_RUN_LIMIT]
                    st.session_state[TRAINING_RUNS_KEY] = runs
                    _prune_run_caches(runs)

        records = tuple(run.record for run in runs)
        with _section("training-history"):
            _card_heading("training-history", "History")
            trained = None
            if runs:
                row = _history_row(
                    "training",
                    [run.run_id for run in runs],
                    {**training_columns(records), **timing_columns(records)},
                )
                trained = runs[row]
            else:
                st.caption("No training runs yet. Train a model to add one.")
        with _section("app-results"):
            _card_heading("training-results", "Results")
            if trained is None:
                st.caption("Training results appear here after the first successful run.")
            else:
                st.caption(
                    f"Run {trained.run_id} · {trained.mode.title} · "
                    f"{_count(len(trained.result.history), 'epoch')}"
                )
                _render_results(trained)

    _render_testing(trained)
    return LabSnapshot(
        class_count=class_count,
        source=str(source),
        mode=settings.mode,
        batch_size=settings.batch_size,
        val_percent=settings.val_percent,
        seed=settings.seed,
        device_label=settings.device_label,
        device=settings.device,
        trained=trained,
        inference_backend=settings.inference_backend,
        precision=settings.precision,
        training_records=records,
    )


def _history_row(
    key: str, run_ids: Sequence[int], columns: dict[str, Sequence[str | int | float]]
) -> int:
    st.caption("Newest first. Select a row to view its results.")
    # A new run changes the widget identity so an old selected row index cannot carry over.
    event = st.dataframe(
        {"Run": run_ids, **columns},
        key=f"{key}-history-table-{run_ids[0]}",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row-required",
        selection_default={"selection": {"rows": [0]}},
    )
    return event.selection.rows[0]


def _prune_run_caches(runs: Sequence[Artifact]) -> None:
    retained = {run.run_id for run in runs}
    for cache in ("coreml_exports", "inference_timings"):
        entries = st.session_state.get(cache, {})
        for key in tuple(entries):
            if key[0] not in retained:
                del entries[key]


@contextmanager
def _section(key: str) -> Iterator[None]:
    """One band of the app window. The keyed block is styled and padded; the content
    sits in an inner block, which Streamlit sizes to fit inside that padding."""
    with st.container(key=key), st.container():
        yield


def _section_head(label: str, meta: str = "") -> str:
    return (
        f'<div class="ic-head"><span class="ic-label">{html.escape(label)}</span>'
        f'<span class="ic-meta">{html.escape(meta)}</span></div>'
    )


def _card_heading(anchor: str, label: str) -> None:
    st.html(f'<h4 id="{html.escape(anchor)}">{html.escape(label)}</h4>')


def _source_picker() -> str:
    source = st.radio(
        "Image source",
        options=list(SOURCE_LABELS),
        format_func=SOURCE_LABELS.__getitem__,
        horizontal=True,
        key="source",
        index=2,
        label_visibility="collapsed",
    )
    st.caption(_source_caption(str(source)))
    return str(source)


def _source_caption(source: str) -> str:
    if source == "shapes":
        return (
            f"Circles, squares, and triangles drawn by the app, {EXAMPLE_IMAGES_PER_CLASS} "
            "per class. Simple on purpose, so a short run shows clear curves."
        )
    if source == "public":
        return (
            "Public CIFAR-10 images: airplane, automobile, and bird, "
            f"{PUBLIC_IMAGES_PER_CLASS} labeled images per class. Downloaded once, then "
            "cached on this machine."
        )
    return (
        f"Your own images: {MIN_CLASSES} to {MAX_CLASSES} classes, each with a label and at "
        f"least {MIN_IMAGES_PER_CLASS} images. PNG, JPEG, WebP, or BMP."
    )


def _render_train_status(
    groups: list[LabeledImages] | None,
    split: SplitData | None,
    problem: tuple[str, str] | None,
) -> None:
    if problem is not None:
        level, message = problem
        if level == "info":
            st.info(message)
        else:
            st.error(message)
    elif groups is None:
        st.caption("Fix the training data above to train.")
    elif split is not None:
        st.caption(
            f"{_count(len(split.train_images), 'training image')} · "
            f"{_count(len(split.val_images), 'validation image')} held out to score the run."
        )


def _ensure_state() -> None:
    if "class_ids" not in st.session_state:
        st.session_state.class_ids = [1, 2, 3]
        st.session_state.next_class_id = 4


def _slot_count(source: str) -> int:
    if source in ("shapes", "public"):
        return 3
    return len(st.session_state.class_ids)


def _sidebar() -> Settings:
    concepts = CONCEPTS
    st.sidebar.header("Outline")
    sections = (
        ("Lessons", LESSONS_ANCHOR),
        ("Training", TRAINING_ANCHOR),
        ("Testing", TESTING_ANCHOR),
    )
    links = "".join(f'<li><a href="#{anchor}">{label}</a></li>' for label, anchor in sections)
    st.sidebar.html(f'<nav aria-label="Outline"><ul>{links}</ul></nav>')
    st.sidebar.header("Settings")
    st.sidebar.caption(
        "Training changes apply on your next run; Testing hardware controls Lesson 8 measurements."
    )
    hardware = detect_hardware()
    with st.sidebar.container(border=True, key="hardware-panel"):
        st.subheader("Hardware")
        gpu = next(option for option in hardware.inference if option.key in {"cuda", "mps", "gpu"})
        neural_engine = next(option for option in hardware.inference if option.key == "CPU_AND_NE")
        devices = {"cpu": "CPU"}
        if gpu.available and gpu.key in {"cuda", "mps"}:
            devices[gpu.key] = "GPU"
        with st.container(key="hardware-backward"):
            device = st.radio(
                "Training",
                options=tuple(devices),
                format_func=devices.__getitem__,
            )
            if not gpu.available:
                with st.container(key="hardware-training-gpu"):
                    st.radio(
                        "GPU unavailable",
                        options=("GPU",),
                        index=None,
                        disabled=True,
                        label_visibility="collapsed",
                        key="training-gpu-unavailable",
                    )
        coreml_reason = next(
            option.reason for option in hardware.inference if option.key == "CPU_ONLY"
        )
        with st.container(key="hardware-forward"):
            if coreml_reason is None:
                st.markdown("**Testing**")
                cpu_selected = st.checkbox("CPU", value=True, key="inference-cpu")
                neural_available = hardware.apple_silicon and neural_engine.available
                with st.container(key="hardware-inference-neural"):
                    neural_selected = st.checkbox(
                        "Neural Engine",
                        value=False,
                        disabled=not (neural_available and cpu_selected),
                        key=f"inference-{neural_engine.key}",
                    )
                with st.container(key="hardware-inference-gpu"):
                    gpu_selected = st.checkbox(
                        "GPU",
                        value=False,
                        disabled=not gpu.available,
                        key=f"inference-{gpu.key}",
                    )
                inference_backend = inference_configuration(
                    cpu=cpu_selected,
                    neural_engine=neural_selected and neural_available,
                    gpu=gpu.key if gpu_selected and gpu.available else None,
                )
            else:
                inference_backend = st.radio(
                    "Testing",
                    options=tuple(devices),
                    format_func=devices.__getitem__,
                    key="inference-device",
                )
                if not gpu.available:
                    with st.container(key="hardware-inference-gpu-unavailable"):
                        st.radio(
                            "GPU unavailable",
                            options=("GPU",),
                            index=None,
                            disabled=True,
                            label_visibility="collapsed",
                            key="inference-gpu-unavailable",
                        )

        with st.container(key="hardware-precision"):
            precision: Precision = st.radio(
                "Precision",
                options=("float32", "float16"),
                key="coreml_precision",
            )

        render_hardware_download()

    mode = st.sidebar.selectbox(
        "Learning mode",
        options=[LearningMode.TRANSFER, LearningMode.NOVEL],
        format_func=_mode_label,
        help=concepts["transfer_learning"].summary,
        **_PLAIN_DROPDOWN,
    )
    learning_rate = float(
        st.sidebar.select_slider(
            "Learning rate",
            options=LEARNING_RATES,
            value=DEFAULT_LEARNING_RATE,
            format_func=lambda value: f"{value:.4g}",
            help=concepts["learning_rate"].summary,
        )
    )
    batch_size = int(
        st.sidebar.number_input(
            "Batch size",
            min_value=MIN_BATCH_SIZE,
            max_value=MAX_BATCH_SIZE,
            value=DEFAULT_BATCH_SIZE,
            step=1,
            help=concepts["batch_size"].summary,
        )
    )
    epochs = int(
        st.sidebar.slider(
            "Training epochs",
            min_value=1,
            max_value=MAX_EPOCHS,
            value=DEFAULT_EPOCHS,
            help=concepts["epochs"].summary,
        )
    )
    val_percent = int(
        st.sidebar.slider(
            "Validation split (%)",
            min_value=10,
            max_value=50,
            value=DEFAULT_VAL_PERCENT,
            step=5,
            help=concepts["validation"].summary,
        )
    )
    with st.sidebar.container(key="sidebar-training-options"):
        shuffle = bool(
            st.checkbox(
                "Shuffle training images",
                value=DEFAULT_SHUFFLE,
                help=concepts["shuffle"].summary,
            )
        )
        augment = bool(
            st.checkbox(
                "Augment training images",
                value=DEFAULT_AUGMENT,
                help=concepts["augmentation"].summary,
            )
        )
    seed = int(
        st.sidebar.number_input(
            "Random seed",
            min_value=0,
            max_value=1_000_000,
            value=DEFAULT_SEED,
            step=1,
            help=concepts["seed"].summary,
        )
    )
    return Settings(
        device_label=devices[device],
        device=device,
        mode=mode,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        val_percent=val_percent,
        shuffle=shuffle,
        augment=augment,
        seed=seed,
        inference_backend=inference_backend,
        precision=precision,
    )


# Newer Streamlit can turn off typing in a selectbox; older versions lack the argument.
_PLAIN_DROPDOWN = (
    {"filter_mode": None} if "filter_mode" in inspect.signature(st.selectbox).parameters else {}
)


def _mode_label(mode: LearningMode) -> str:
    if mode is LearningMode.TRANSFER:
        return "Pretrained"
    return "From Scratch"


def _render_training_data(source: str) -> list[LabeledImages] | None:
    """One card per class, the same for every source. ``None`` until the cards are usable."""
    head = st.empty()
    if source == "upload":
        groups, complete = _upload_groups()
    else:
        loaded = _builtin_groups(source)
        groups, complete = loaded or [], loaded is not None
    total = sum(len(group.images) for group in groups)
    head.markdown(
        _section_head(
            "Training data",
            f"{_count(len(groups), 'class', 'classes')} · {_count(total, 'image')}",
        ),
        unsafe_allow_html=True,
    )
    return groups if complete else None


def _builtin_groups(source: str) -> list[LabeledImages] | None:
    try:
        groups = make_shape_dataset() if source == "shapes" else _public_image_groups()
    except (DatasetError, RuntimeError, urllib.error.URLError, TimeoutError, OSError) as exc:
        st.error(str(exc))
        return None
    for position, group in enumerate(groups, start=1):
        with st.container(border=True, key=f"class_card_{source}_{position}"):
            _card_header(position)
            label_column, images_column = st.columns(CARD_COLUMNS, gap="medium")
            label_column.text_input(
                "Label",
                value=group.label,
                key=f"builtin_label_{source}_{position}",
                disabled=True,
            )
            with images_column:
                _render_thumbnails(group.images)
    return groups


@st.cache_resource(show_spinner="Downloading the public CIFAR-10 dataset...")
def _cached_public_image_groups() -> list[LabeledImages]:
    return make_cifar_dataset()


def _public_image_groups() -> list[LabeledImages]:
    try:
        return _cached_public_image_groups()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the public CIFAR-10 dataset. Check your network connection "
            "and try Built-in images again."
        ) from exc


def _upload_groups() -> tuple[list[LabeledImages], bool]:
    """The editable cards. ``False`` when a file in any card cannot be read."""
    groups: list[LabeledImages] = []
    complete = True
    removable = len(st.session_state.class_ids) > MIN_CLASSES
    for position, class_id in enumerate(list(st.session_state.class_ids), start=1):
        with st.container(border=True, key=f"class_card_upload_{class_id}"):
            _card_header(position, int(class_id) if removable else None)
            label_column, images_column = st.columns(CARD_COLUMNS, gap="medium")
            with label_column:
                label = st.text_input("Label", key=f"label_{class_id}", placeholder="e.g. daisy")
                files = st.file_uploader(
                    "Images",
                    key=f"files_{class_id}",
                    accept_multiple_files=True,
                    type=UPLOAD_TYPES,
                )
            images: list[Image.Image] = []
            with images_column:
                try:
                    images = [
                        open_uploaded_file(file.getvalue(), file.name) for file in files or ()
                    ]
                except DatasetError as exc:
                    st.error(str(exc))
                    images = []
                    complete = False
                else:
                    _render_thumbnails(images)
            groups.append(LabeledImages(str(label).strip(), tuple(images)))
    st.button(
        "Add class",
        key="add_class",
        icon=":material/add:",
        disabled=len(st.session_state.class_ids) >= MAX_CLASSES,
        on_click=_add_class,
    )
    return groups, complete


def _card_header(position: int, removable_id: int | None = None) -> None:
    """The class number, and a Remove button for ``removable_id`` when one is given."""
    title, action = st.columns((5, 1), vertical_alignment="center")
    title.markdown(f"**Class {position}**")
    if removable_id is not None:
        with action:
            st.button(
                "Remove",
                key=f"remove_{removable_id}",
                type="tertiary",
                icon=":material/close:",
                on_click=_remove_class,
                args=(removable_id,),
            )


def _render_thumbnails(images: Sequence[Image.Image]) -> None:
    if not images:
        st.markdown(
            '<div class="ic-empty">Images you add appear here</div>',
            unsafe_allow_html=True,
        )
        return
    shown = images[:THUMBNAIL_LIMIT]
    st.image([_thumbnail(image) for image in shown], width=THUMBNAIL_WIDTH)
    caption = _count(len(images), "image")
    if len(images) > len(shown):
        caption += f" · showing {len(shown)}"
    st.caption(caption)


def _thumbnail(image: Image.Image) -> Image.Image:
    """A centered square crop, so every class shows an even strip of tiles."""
    side = min(THUMBNAIL_PIXELS, *image.size)
    return ImageOps.fit(image, (side, side), Image.Resampling.LANCZOS)


def _count(number: int, singular: str, plural: str | None = None) -> str:
    return f"{number} {singular if number == 1 else plural or singular + 's'}"


def _add_class() -> None:
    class_ids = list(st.session_state.class_ids)
    if len(class_ids) >= MAX_CLASSES:
        return
    class_ids.append(int(st.session_state.next_class_id))
    st.session_state.class_ids = class_ids
    st.session_state.next_class_id = int(st.session_state.next_class_id) + 1


def _remove_class(class_id: int) -> None:
    class_ids = [item for item in st.session_state.class_ids if item != class_id]
    if len(class_ids) < MIN_CLASSES:
        return
    st.session_state.class_ids = class_ids


def _is_unstarted(groups: list[LabeledImages]) -> bool:
    return all(not group.label and not group.images for group in groups)


def _try_split(
    groups: list[LabeledImages],
    settings: Settings,
) -> tuple[SplitData | None, tuple[str, str] | None]:
    if _is_unstarted(groups):
        return None, (
            "info",
            "Add a label and at least two images to each class, or switch to the built-in shapes.",
        )
    try:
        return split_dataset(groups, settings.val_fraction, settings.seed), None
    except DatasetError as exc:
        return None, ("error", str(exc))


def _run_training(split: SplitData, settings: Settings, run_id: int) -> Artifact | None:
    progress = st.progress(0.0, text=_prepare_text(settings))

    def on_epoch(history: tuple) -> None:
        last = history[-1]
        progress.progress(
            last.epoch / settings.epochs,
            text=(
                f"Epoch {last.epoch} of {settings.epochs}"
                f" · train loss {last.train_loss:.3f}"
                f" · validation loss {last.val_loss:.3f}"
            ),
        )

    try:
        model, result = train_classifier(
            split,
            mode=settings.mode,
            epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            batch_size=settings.batch_size,
            seed=settings.seed,
            shuffle=settings.shuffle,
            augment=settings.augment,
            device=settings.device,
            on_epoch=on_epoch,
        )
    except UserFacingError as exc:
        progress.empty()
        st.error(str(exc))
        return None
    except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError, OSError) as exc:
        progress.empty()
        if settings.mode is LearningMode.TRANSFER and _is_download_error(exc):
            st.error(_DOWNLOAD_MESSAGE)
            return None
        raise

    progress.progress(1.0, text="Training finished.")
    return Artifact(
        model=model,
        class_names=split.class_names,
        result=result,
        device=settings.device,
        mode=settings.mode,
        val_images=split.val_images,
        run_id=run_id,
        record=make_run_record(
            result,
            mode=settings.mode.title,
            learning_rate=settings.learning_rate,
            batch_size=settings.batch_size,
            epochs=settings.epochs,
            augment=settings.augment,
            device_label=settings.device_label,
            seed=settings.seed,
        ),
    )


def _prepare_text(settings: Settings) -> str:
    if settings.mode is LearningMode.TRANSFER:
        return (
            "Preparing ResNet-18. The first Pretrained run downloads about 45 MB of ImageNet "
            "weights."
        )
    return "Preparing ResNet-18 from random weights."


def _is_download_error(exc: BaseException) -> bool:
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return True
    message = str(exc).lower()
    tokens = ("download", "certificate", "urlerror", "http", "network", "timed out")
    return any(token in message for token in tokens)


def _render_results(artifact: Artifact) -> None:
    history = artifact.result.history
    _render_metrics(artifact)
    curves, confusion, per_class = st.tabs(RESULT_TABS)
    with curves:
        _show_figure(plot_history(history))
    with confusion:
        _, matrix, _ = st.columns((1, 3, 1))
        with matrix:
            _show_figure(plot_confusion(artifact.result.confusion, artifact.class_names))
    with per_class:
        _render_class_table(artifact)


def _render_metrics(artifact: Artifact) -> None:
    history = artifact.result.history
    last = history[-1]
    seconds = sum(epoch.train_seconds + epoch.val_seconds for epoch in history)
    tiles = (
        ("Validation accuracy", f"{last.val_accuracy:.0%}"),
        ("Validation loss", f"{last.val_loss:.3f}"),
        ("Training accuracy", f"{last.train_accuracy:.0%}"),
        ("Training time", f"{seconds:.1f} s" if seconds > 0 else "—"),
    )
    for column, (label, value) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(label, value, border=True)


def _render_class_table(artifact: Artifact) -> None:
    names: list[str] = []
    supports: list[int] = []
    corrects: list[int] = []
    accuracies: list[str] = []
    for index, name in enumerate(artifact.class_names):
        row = artifact.result.confusion[index]
        accuracy = artifact.result.per_class_accuracy[index]
        names.append(name)
        supports.append(sum(row))
        corrects.append(row[index])
        accuracies.append("—" if accuracy != accuracy else f"{accuracy:.0%}")
    st.table(
        {
            "Class": names,
            "Validation images": supports,
            "Correct": corrects,
            "Accuracy": accuracies,
        }
    )


def _render_testing(trained: Artifact | None) -> None:
    st.subheader("Testing", anchor=TESTING_ANCHOR)
    st.caption("Classify an image with the model selected in Training History.")
    runs: tuple[TestingRun, ...] = st.session_state.get(TESTING_RUNS_KEY, ())
    with st.container(key="testing-card"):
        with _section("testing-images"):
            _card_heading("testing-images", "Images")
            if trained is None:
                st.info("Train a model before testing an image.")
            else:
                st.caption(f"Using training run {trained.run_id} · {trained.mode.title}")
            upload = st.file_uploader(
                "Image to classify",
                type=UPLOAD_TYPES,
                key="prediction_file",
                disabled=trained is None,
            )
            clicked = st.button(
                "Test image",
                key="test_image",
                type="primary",
                disabled=upload is None or trained is None,
            )
            if clicked and upload is not None and trained is not None:
                run_id = runs[0].run_id + 1 if runs else 1
                run = _test_image(run_id, trained, upload.name, upload.getvalue())
                if run is not None:
                    runs = (run, *runs)[:_RUN_LIMIT]
                    st.session_state[TESTING_RUNS_KEY] = runs
        with _section("testing-history"):
            _card_heading("testing-history", "History")
            selected = None
            if runs:
                row = _history_row(
                    "testing",
                    [run.run_id for run in runs],
                    {
                        "Image": [run.filename for run in runs],
                        "Training run": [run.training_run_id for run in runs],
                        "Prediction": [run.class_names[run.winner] for run in runs],
                        "Confidence": [f"{run.probabilities[run.winner]:.1%}" for run in runs],
                    },
                )
                selected = runs[row]
            else:
                st.caption("No testing runs yet. Use Test image to add one.")
        with _section("testing-results"):
            _card_heading("testing-results", "Results")
            if selected is None:
                st.caption("Predictions appear here after the first successful test.")
            else:
                _render_prediction(selected)


def _test_image(run_id: int, artifact: Artifact, filename: str, data: bytes) -> TestingRun | None:
    try:
        image = open_uploaded_file(data, filename)
    except DatasetError as exc:
        st.error(str(exc))
        return None
    try:
        probabilities = predict_probabilities(
            artifact.model,
            image_to_model_input(image),
            artifact.device,
        )
    except RuntimeError as exc:
        st.error(f"Could not run the model on {artifact.device}. ({exc})")
        return None
    if len(probabilities) != len(artifact.class_names):
        st.error("The saved model does not match these classes. Train again.")
        return None
    image.thumbnail((TEST_PREVIEW_WIDTH * 2, TEST_PREVIEW_WIDTH * 2))
    return TestingRun(
        run_id, artifact.run_id, filename, image, artifact.class_names, tuple(probabilities)
    )


def _render_prediction(run: TestingRun) -> None:
    st.caption(f"Test {run.run_id} · {run.filename} · Training run {run.training_run_id}")
    left, right = st.columns((1, 1.3), gap="large", vertical_alignment="center")
    with left, st.container(key="prediction-result"):
        st.image(run.image, width=TEST_PREVIEW_WIDTH)
        st.markdown(f"**{run.class_names[run.winner]}**")
        st.markdown(f"{run.probabilities[run.winner]:.1%} confidence")
    with right:
        _show_figure(plot_probabilities(run.class_names, run.probabilities))
    st.caption(
        "Testing resizes and normalizes the image, just like validation. "
        + CONCEPTS["confidence"].summary
    )


def _show_figure(figure: Figure) -> None:
    st.pyplot(figure)
    plt.close(figure)
