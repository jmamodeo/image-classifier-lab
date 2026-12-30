"""Streamlit interface for Lessons in AI from an Image Classifier."""

from __future__ import annotations

import html
import inspect
import urllib.error
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from time import perf_counter
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import streamlit as st
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageOps

from app.coreml import (
    COMPUTE_UNITS,
    WARMUP_RUNS,
    Precision,
    coreml_predictor,
    export_model,
)
from app.data import (
    MAX_CLASSES,
    MIN_CLASSES,
    LabeledImages,
    SplitData,
    image_fingerprint,
    image_to_model_input,
    open_uploaded_file,
    split_dataset,
)
from app.errors import DatasetError, TrainingError, UserFacingError
from app.examples import (
    BUILTIN_CLASS_SIZES,
    FRUIT_LABELS,
    PUBLIC_LABELS,
    make_cifar_dataset,
    make_cifar_test_candidates,
    make_fruit_dataset,
    make_fruit_test_candidates,
    select_test_groups,
)
from app.explanations import CONCEPTS
from app.hardware import INFERENCE_LABELS, coreml_configuration, detect_hardware
from app.hardware_download import render_hardware_download
from app.lesson_ui import HEADING_JUMP_KEY_PREFIX, scroll_to_heading
from app.measure import RunRecord, make_run_record
from app.model import LearningMode
from app.network_diagram import INPUT_LABELS, HighlightMode, network_diagram_svg
from app.plots import plot_confusion, plot_history, plot_probabilities
from app.training import (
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
    predict_batch_probabilities,
    resolve_batching,
    train_classifier,
)

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile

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
_TRAINING_HISTORY_ANCHOR = "training-history"
_TRAINING_HISTORY_JUMP = "_training_history_jump"
_TRAINING_HISTORY_JUMPED = "_training_history_jumped"
_RUN_LIMIT = 8
_BUILTIN_POOL_SIZE = max(BUILTIN_CLASS_SIZES.values())
_TEST_PROGRESS_INTERVAL = 8
_TEST_CLASS_LABEL = "Class expected"
UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
SOURCE_LABELS = {
    "fruits": "Simple images",
    "scenes": "Complex images",
    "upload": "Upload your own",
}
_DOWNLOAD_MESSAGE = (
    "Could not download the ImageNet weights for transfer mode. Check the network "
    "connection, or switch to From Scratch mode, which starts from random weights and does "
    "not download anything."
)


@dataclass(frozen=True)
class Settings:
    """The sidebar settings for training and inference."""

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


@dataclass(frozen=True)
class TrainingInputs:
    source: str
    class_size: str | None
    images_before_split: int
    validation_percent: int
    shuffle: bool


@dataclass(frozen=True)
class ModelTraining:
    record: RunRecord
    inputs: TrainingInputs | None
    hardware: str | None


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
    image_fingerprints: frozenset[bytes]
    inputs: TrainingInputs | None = None


@dataclass(frozen=True)
class TestingImage:
    filename: str
    group: str
    expected: str | None
    content: Image.Image | UploadedFile

    def open(self) -> Image.Image:
        if isinstance(self.content, Image.Image):
            return self.content
        return open_uploaded_file(self.content.getvalue(), self.filename)


@dataclass(frozen=True)
class TestingPrediction:
    filename: str
    group: str
    expected: str | None
    preview: bytes
    probabilities: tuple[float, ...]

    @property
    def winner(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)


@dataclass(frozen=True)
class TestingRun:
    run_id: int
    training_run_id: int
    source: str
    class_names: tuple[str, ...]
    predictions: tuple[TestingPrediction, ...]
    elapsed_seconds: float
    prediction_seconds: float
    backend: str
    precision: Precision
    class_size: str | None
    training_model: str | None = None
    model_training: ModelTraining | None = None

    def score(self) -> tuple[int, int]:
        correct = labeled = 0
        for prediction in self.predictions:
            if prediction.expected is not None:
                labeled += 1
                correct += (
                    prediction.expected.casefold() == self.class_names[prediction.winner].casefold()
                )
        return correct, labeled


APP_TITLE = "Image Classifier Lab"
WELCOME_TITLE = "Welcome to Image Classifier Lab"
# A class card's header row: its Remove button sits in a column sized to fit the label.
_CARD_HEADER = (
    '[class*="st-key-class_card_"] [data-testid="stHorizontalBlock"]:has([class*="st-key-remove_"])'
)
_METRIC_ROW = (
    ':is(.st-key-app-results, .st-key-testing-results) [data-testid="stHorizontalBlock"]'
    ':has(> [data-testid="stColumn"] [data-testid="stMetric"])'
    ":not(:has(.st-key-prediction-result))"
)
# Keyed containers get an ``st-key-`` class for styling the workspace cards.
_STYLES = f"""
<style>
h1#welcome-to-image-classifier-lab {{
    font-family: Georgia, serif;
    font-style: italic;
    font-weight: 700;
}}
/* Extra room above each major section so it reads as a new part of the page. */
.stElementContainer:has(:is(#{TRAINING_ANCHOR}, #{TESTING_ANCHOR})) {{
    margin-top: 1.5rem;
}}
/* Scroll scripts come and go between reruns; keep them from taking up a row. */
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-{HEADING_JUMP_KEY_PREFIX}"]),
.stVerticalBlock > [class*="st-key-{HEADING_JUMP_KEY_PREFIX}"] {{
    position: absolute;
    width: 0;
    height: 0;
    overflow: hidden;
}}
/* A quiet note where the video lesson will go; no box, border, or extra height. */
.st-key-video-lesson-placeholder {{
    margin-top: 0.5rem;
}}
.st-key-video-lesson-placeholder [data-testid="stCaptionContainer"] p {{
    font-size: 0.8rem;
    opacity: 0.6;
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
.st-key-hardware-forward [role="radiogroup"] {{
    min-height: 0;
}}
.st-key-hardware-testing-heading [data-testid="stMarkdown"] p > span:last-child,
.st-key-hardware-testing-heading [data-testid="stMarkdown"] p > span:last-child > label {{
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    margin: 0;
    padding: 0;
    width: 1rem;
}}
.st-key-hardware-testing-heading [data-testid="stMarkdown"] p > span:last-child {{
    margin-left: 2.7px;
}}
.st-key-hardware-forward,
.st-key-hardware-precision {{
    padding-top: 0.75rem;
    border-top: 1px solid rgba(23, 32, 42, 0.12);
}}
.st-key-local-download-footer {{
    margin-top: 1.5rem;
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
    /* Same spacing as the default gap between elements inside each card section. */
    --ic-card-gap: 1rem;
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
#{_TRAINING_HISTORY_ANCHOR} {{
    scroll-margin-top: 4.5rem;
}}
.st-key-app-toolbar,
.st-key-testing-toolbar,
.st-key-app-data,
.st-key-app-train,
.st-key-app-results,
.st-key-training-history,
.st-key-testing-images,
.st-key-testing-action,
.st-key-testing-history,
.st-key-testing-results {{
    padding: var(--ic-card-gap) 1.25rem 1.15rem;
    border-top: 1px solid rgba(23, 32, 42, 0.09);
}}
.st-key-app-toolbar,
.st-key-testing-toolbar {{
    padding-top: 0.8rem;
    padding-bottom: 0.8rem;
    border-top: none;
    border-radius: 13px 13px 0 0;
    background: rgba(23, 32, 42, 0.03);
}}
:is(.st-key-app-toolbar, .st-key-testing-toolbar) [data-testid="stHtml"] h4 {{
    margin: 0;
}}
/* Give the network diagram the same room as other elements in the cards.
   Streamlit markdown has a negative bottom margin, which would put the button
   right against the diagram. */
[data-testid="stMarkdownContainer"]:has(> .ic-network-diagram) {{
    margin-bottom: 0;
}}
.ic-network-diagram {{
    padding: var(--ic-card-gap, 1rem) 0;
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
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] {{
    display: inline-flex;
    flex-wrap: wrap;
    gap: 2px;
    padding: 3px;
    border-radius: 10px;
    background: rgba(23, 32, 42, 0.08);
}}
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] label {{
    margin: 0;
    padding: 0.3rem 0.95rem;
    border-radius: 8px;
    cursor: pointer;
}}
/* The radio dot: the label's first div in older Streamlit, nested a level deeper in newer. */
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] label > div:first-child,
:is(.st-key-source, .st-key-testing-source)
[role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {{
    display: none;
}}
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] label:has(input:checked) {{
    background: #ffffff;
    box-shadow: 0 1px 3px rgba(23, 32, 42, 0.16);
}}
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] label:has(input:checked) p {{
    color: #1f4e79;
    font-weight: 600;
}}
:is(.st-key-source, .st-key-testing-source) [role="radiogroup"] label:has(input:focus-visible) {{
    outline: 2px solid #1f4e79;
    outline-offset: 1px;
}}
.st-key-app-data img,
.st-key-testing-images img {{
    border-radius: 6px;
}}
[class*="st-key-class_card_"] [data-testid="stFileUploaderDropzoneInstructions"] {{
    display: none;
}}
[class*="st-key-remove_"] [data-testid="stButton"] {{
    display: flex;
    justify-content: flex-end;
}}
/* Newer Streamlit shrinks a button's container to fit it, so push the container right too. */
[class*="st-key-remove_"] {{
    margin-left: auto;
}}
@media (min-width: 641px) {{
    {_CARD_HEADER} > [data-testid="stColumn"]:first-child {{
        flex: 1 1 0;
        min-width: 0;
    }}
    {_CARD_HEADER} > [data-testid="stColumn"]:last-child {{
        flex: 0 0 auto;
        width: auto;
    }}
}}
.st-key-prediction-result [data-testid="stImage"] img {{
    aspect-ratio: 1;
    object-fit: contain;
}}
/* Keep tiles equal in size across wrapped rows without clipping longer values. */
{_METRIC_ROW} {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 7.5rem), 1fr));
    grid-auto-rows: 1fr;
}}
{_METRIC_ROW} > [data-testid="stColumn"] {{
    min-width: 0;
    width: auto;
}}
{_METRIC_ROW} [data-testid="stElementContainer"]:has(> [data-testid="stMetric"]),
{_METRIC_ROW} [data-testid="stMetric"] {{
    height: 100%;
}}
:is(.st-key-app-results, .st-key-testing-results) [data-testid="stMetricLabel"] {{
    min-height: 2.5em;
    align-items: flex-start;
}}
:is(.st-key-app-results, .st-key-testing-results)
:is([data-testid="stMetricLabel"], [data-testid="stMetricValue"]) * {{
    overflow: visible;
    overflow-wrap: anywhere;
    white-space: normal;
    text-overflow: clip;
}}
:is(.st-key-app-results, .st-key-testing-results) [data-testid="stMetricLabel"] * {{
    line-height: 1.25;
}}
:is(.st-key-app-results, .st-key-testing-results) [data-testid="stMetricValue"] {{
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
    _render_video_lesson()
    _render_workspace(settings)


VIDEO_LESSON_PLACEHOLDER = "Video lesson coming soon"


def _render_video_lesson() -> None:
    """Hold the spot between the welcome and Training for a future pre-recorded video.

    For now this is one muted caption. To show the video later, replace the caption
    here with the player; nothing else in the page flow needs to change.
    """
    with st.container(key="video-lesson-placeholder"):
        st.caption(VIDEO_LESSON_PLACEHOLDER)


def _render_workspace(settings: Settings) -> None:
    """Render the Training and Testing cards."""
    st.subheader("Training", anchor=TRAINING_ANCHOR)
    runs: tuple[Artifact, ...] = st.session_state.get(TRAINING_RUNS_KEY, ())
    with st.container(key="training-card"):
        with _section("app-toolbar"):
            _card_heading("training-images", "Images")
            source = _source_picker("Image source", key="source")
        with _section("app-data"):
            groups, class_size = _render_training_data(source)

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
            _render_train_status(groups, problem)
            _render_network_diagram(
                _diagram_class_names(source),
                source=source,
                scratch=settings.mode is LearningMode.NOVEL,
                key="training-network",
            )
            with st.container(horizontal=True, horizontal_alignment="right"):
                clicked = st.button(
                    "Train model",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=split is None,
                    key="train_model",
                )
            if clicked and split is not None:
                run_id = runs[0].run_id + 1 if runs else 1
                artifact = _run_training(split, settings, run_id, source, class_size)
                if artifact is not None:
                    runs = (artifact, *runs)[:_RUN_LIMIT]
                    st.session_state[TRAINING_RUNS_KEY] = runs
                    _prune_run_caches(runs)

        with _section(_TRAINING_HISTORY_ANCHOR):
            trained = _render_training_history(runs)
        with _section("app-results"):
            _card_heading("training-results", "Results")
            if trained is None:
                st.caption("Training results appear here after the first successful run.")
            else:
                _render_results(trained)

    _render_testing(trained, settings, training_runs=runs)


HistoryValue = str | int | float | None


def _history_row(key: str, rows: Sequence[dict[str, HistoryValue]], *, default_row: int = 0) -> int:
    event = st.dataframe(
        rows,
        key=key,
        width="stretch",
        hide_index=True,
        column_order=tuple(rows[0]),
        column_config={
            "Run": st.column_config.NumberColumn(width=60, pinned=True),
            "Test accuracy": st.column_config.TextColumn(help="Accuracy on scored images only."),
            "Model training run": st.column_config.NumberColumn(
                help="Select a test row, then use its View training run action."
            ),
        },
        on_select="rerun",
        selection_mode="single-row-required",
        selection_default={"selection": {"rows": [default_row]}},
    )
    return event.selection.rows[0]


def _model_training(run: Artifact) -> ModelTraining:
    return ModelTraining(run.record, getattr(run, "inputs", None), INFERENCE_LABELS.get(run.device))


def _training_settings(
    training: ModelTraining | None, *, legacy_mode: str | None = None
) -> dict[str, HistoryValue]:
    record = training.record if training else None
    inputs = training.inputs if training else None
    return {
        "Learning mode": record.mode if record else legacy_mode,
        "Learning rate": record.learning_rate if record else None,
        "Batch size": record.batch_size if record else None,
        "Epochs": record.epochs if record else None,
        "Validation split (%)": inputs.validation_percent if inputs else None,
        "Shuffle training images": ("On" if inputs.shuffle else "Off") if inputs else None,
        "Augment training images": ("On" if record.augment else "Off") if record else None,
        "Random seed": record.seed if record else None,
    }


def _training_dataset(inputs: TrainingInputs | None) -> dict[str, HistoryValue]:
    return {
        "Training image source": SOURCE_LABELS[inputs.source] if inputs else None,
        "Training class size": inputs.class_size if inputs else None,
        "Images before split": inputs.images_before_split if inputs else None,
    }


def _open_training_run(newest_run_id: int, target_run_id: int) -> None:
    _, _, previous = st.session_state.get(_TRAINING_HISTORY_JUMP, (0, 0, 0))
    st.session_state[_TRAINING_HISTORY_JUMP] = (newest_run_id, target_run_id, previous + 1)


def _render_training_history(runs: Sequence[Artifact]) -> Artifact | None:
    _card_heading(_TRAINING_HISTORY_ANCHOR, "History")
    if not runs:
        st.caption("No training runs yet. Train a model to add one.")
        return None

    newest, target, jump = st.session_state.get(_TRAINING_HISTORY_JUMP, (0, 0, 0))
    run_ids = [run.run_id for run in runs]
    key = f"training-history-table-{run_ids[0]}"
    default_row = 0
    has_target = newest == run_ids[0] and target in run_ids
    if has_target:
        # A fresh widget applies the jump without overriding subsequent row selections.
        key += f"-jump-{jump}"
        default_row = run_ids.index(target)
    rows = []
    for run in runs:
        training = _model_training(run)
        settings = _training_settings(training)
        rows.append(
            {
                "Run": run.run_id,
                "Validation accuracy": f"{run.record.final_val_accuracy:.1%}",
                "Total training time": _total_training_time(run),
                "Training hardware": training.hardware,
                "Training precision": "float32",
                "Learning mode": settings.pop("Learning mode"),
                **_training_dataset(training.inputs),
                **settings,
            }
        )
    row = _history_row(key, rows, default_row=default_row)
    if has_target and jump != st.session_state.get(_TRAINING_HISTORY_JUMPED):
        st.session_state[_TRAINING_HISTORY_JUMPED] = jump
        scroll_to_heading(_TRAINING_HISTORY_ANCHOR, jump)
    return runs[row]


def _prune_run_caches(runs: Sequence[Artifact]) -> None:
    retained = {run.run_id for run in runs}
    for cache in ("coreml_exports", "inference_timings", "testing_coreml_exports"):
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


def _card_heading(anchor: str, label: str) -> None:
    st.html(f'<h4 id="{html.escape(anchor)}">{html.escape(label)}</h4>')


def _source_picker(label: str, *, key: str) -> str:
    source = st.radio(
        label,
        options=list(SOURCE_LABELS),
        format_func=SOURCE_LABELS.__getitem__,
        horizontal=True,
        key=key,
        index=2,
        label_visibility="collapsed",
    )
    return str(source)


def _diagram_class_names(source: str) -> tuple[str, ...]:
    """Output classes of the network the current Training images would train."""
    if source == "fruits":
        return FRUIT_LABELS
    if source == "scenes":
        return PUBLIC_LABELS
    # One output per upload class card, in card order; an unlabeled card shows its title.
    names = []
    for position, class_id in enumerate(st.session_state.class_ids, start=1):
        label = str(st.session_state.get(f"label_{class_id}", "") or "").strip()
        names.append(label or f"Class {position}")
    return tuple(names)


def _model_source(artifact: Artifact) -> str:
    """The image option a trained model learned from."""
    if artifact.inputs is not None:
        return artifact.inputs.source
    names = tuple(artifact.class_names)
    if names == FRUIT_LABELS:
        return "fruits"
    if names == PUBLIC_LABELS:
        return "scenes"
    return "upload"


def _render_network_diagram(
    class_names: Sequence[str],
    *,
    source: str,
    key: str,
    scratch: bool = False,
    highlight: HighlightMode = "training",
) -> None:
    st.markdown(
        network_diagram_svg(
            class_names,
            scratch=scratch,
            input_label=INPUT_LABELS.get(source, "Your image"),
            key=key,
            highlight=highlight,
        ),
        unsafe_allow_html=True,
    )


def _render_train_status(
    groups: list[LabeledImages] | None,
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


def _ensure_state() -> None:
    if "class_ids" not in st.session_state:
        st.session_state.class_ids = [1, 2, 3]
        st.session_state.next_class_id = 4


def _sidebar() -> Settings:
    concepts = CONCEPTS
    st.sidebar.header("Settings")
    hardware = detect_hardware()
    with st.sidebar.container(border=True, key="hardware-panel"):
        st.subheader("Hardware")
        gpu = next(option for option in hardware.inference if option.key in {"cuda", "mps", "gpu"})
        neural_engine = next(option for option in hardware.inference if option.key == "CPU_AND_NE")
        devices = {"cpu": "CPU"}
        if gpu.available and gpu.key in {"cuda", "mps"}:
            devices[gpu.key] = "GPU"

        def pytorch_choice(label: str, section: str) -> str:
            """The same CPU/GPU choice for Training and for Testing without Core ML."""
            training = section == "training"
            choice = st.radio(
                label,
                options=tuple(devices),
                format_func=devices.__getitem__,
                help=concepts["hardware_training" if training else "hardware_testing"].summary,
                key=None if training else "inference-device",
            )
            if not gpu.available:
                container = (
                    "hardware-training-gpu" if training else "hardware-inference-gpu-unavailable"
                )
                with st.container(key=container):
                    st.radio(
                        "GPU unavailable",
                        options=("GPU",),
                        index=None,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"{section}-gpu-unavailable",
                    )
            return str(choice)

        with st.container(key="hardware-backward"):
            device = pytorch_choice("Training", "training")
        coreml_reason = next(
            option.reason for option in hardware.inference if option.key == "CPU_ONLY"
        )
        with st.container(key="hardware-forward"):
            if hardware.apple_silicon and coreml_reason is None:
                with st.container(key="hardware-testing-heading"):
                    st.markdown("**Testing**", help=concepts["hardware_testing"].summary)

                def reset_neural_engine() -> None:
                    st.session_state["inference-CPU_AND_NE"] = False

                cpu_selected = st.checkbox(
                    "CPU",
                    value=True,
                    key="inference-cpu",
                    on_change=reset_neural_engine,
                )
                neural_selected = False
                if cpu_selected:
                    with st.container(key="hardware-inference-neural"):
                        neural_selected = st.checkbox(
                            "Neural Engine",
                            value=False,
                            disabled=not neural_engine.available,
                            key="inference-CPU_AND_NE",
                        )
                with st.container(key="hardware-inference-gpu"):
                    gpu_selected = st.checkbox(
                        "GPU",
                        value=False,
                        disabled=not gpu.available,
                        key=f"inference-{gpu.key}",
                    )
                inference_backend = coreml_configuration(
                    cpu=cpu_selected,
                    neural_engine=cpu_selected and neural_selected and neural_engine.available,
                    gpu=gpu.key if gpu_selected and gpu.available else None,
                )
                if inference_backend is None:
                    st.caption("Select CPU or GPU to test images.")
            else:
                inference_backend = pytorch_choice("Testing", "inference")

        precision: Precision = "float32"
        if inference_backend in COMPUTE_UNITS:
            with st.container(key="hardware-precision"):
                precision_options: tuple[Precision, Precision] = ("float32", "float16")

                def remember_precision() -> None:
                    st.session_state["saved_coreml_precision"] = st.session_state[
                        "coreml_precision"
                    ]

                saved_precision: Precision = st.session_state.get(
                    "saved_coreml_precision", "float32"
                )
                precision = st.radio(
                    "Precision",
                    options=precision_options,
                    index=precision_options.index(saved_precision),
                    key="coreml_precision",
                    on_change=remember_precision,
                    help=concepts["hardware_precision"].summary,
                )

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
    with st.sidebar:
        render_hardware_download()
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


def _class_size(key: str) -> str:
    saved_key = f"{key}-saved"
    saved = st.session_state.get(saved_key, "Small")
    size = st.selectbox(
        "Class Size",
        tuple(BUILTIN_CLASS_SIZES),
        index=tuple(BUILTIN_CLASS_SIZES).index(saved),
        key=key,
        format_func=lambda label: f"{label} (3 × {BUILTIN_CLASS_SIZES[label]} images)",
        **_PLAIN_DROPDOWN,
    )
    assert size is not None
    st.session_state[saved_key] = size
    return size


def _render_training_data(source: str) -> tuple[list[LabeledImages] | None, str | None]:
    """Render the class cards and return usable groups and the built-in size, if any."""
    if source == "upload":
        groups, complete = _upload_groups()
        return (groups if complete else None), None
    size = _class_size("training-class-size")
    return _builtin_groups(source, BUILTIN_CLASS_SIZES[size]), size


def _builtin_groups(source: str, images_per_class: int) -> list[LabeledImages] | None:
    try:
        pool = _cached_fruit_image_groups() if source == "fruits" else _scene_image_groups()
        groups = [LabeledImages(group.label, group.images[:images_per_class]) for group in pool]
    except (DatasetError, RuntimeError, urllib.error.URLError, TimeoutError, OSError) as exc:
        st.error(str(exc))
        return None
    for position, group in enumerate(groups, start=1):
        with st.container(border=True, key=f"class_card_{source}_{position}"):
            _card_header(f"Class {position}")
            label_column, images_column = st.columns(CARD_COLUMNS, gap="medium")
            label_column.text_input(
                "Label assigned",
                value=group.label,
                key=f"builtin_label_{source}_{position}",
                disabled=True,
            )
            with images_column:
                _render_builtin_thumbnails(group.images)
    return groups


@st.cache_resource
def _cached_fruit_image_groups(*, testing: bool = False) -> list[LabeledImages]:
    if testing:
        return make_fruit_test_candidates(_BUILTIN_POOL_SIZE)
    return make_fruit_dataset(_BUILTIN_POOL_SIZE)


@st.cache_resource(show_spinner="Downloading the public CIFAR-10 dataset...")
def _cached_scene_image_groups(*, testing: bool = False) -> list[LabeledImages]:
    return make_cifar_test_candidates() if testing else make_cifar_dataset(_BUILTIN_POOL_SIZE)


def _scene_image_groups(*, testing: bool = False) -> list[LabeledImages]:
    try:
        return _cached_scene_image_groups(testing=testing)
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            "Could not download the public CIFAR-10 dataset for Complex images. Check your "
            "network connection and try Complex images again, or choose Simple images."
        ) from exc


def _upload_groups() -> tuple[list[LabeledImages], bool]:
    """The editable cards. ``False`` when a file in any card cannot be read."""
    groups: list[LabeledImages] = []
    complete = True
    removable = len(st.session_state.class_ids) > MIN_CLASSES
    for position, class_id in enumerate(list(st.session_state.class_ids), start=1):
        with st.container(border=True, key=f"class_card_upload_{class_id}"):
            _card_header(
                f"Class {position}",
                remove_key=f"remove_{class_id}",
                on_remove=partial(_remove_class, class_id) if removable else None,
            )
            label_column, images_column = st.columns(CARD_COLUMNS, gap="medium")
            with label_column:
                label = st.text_input(
                    "Label assigned", key=f"label_{class_id}", placeholder="e.g. daisy"
                )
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


def _card_header(
    heading: str, *, remove_key: str | None = None, on_remove: Callable[[], None] | None = None
) -> None:
    title, action = st.columns((5, 1), vertical_alignment="center")
    title.markdown(f"**{heading}**")
    if on_remove is not None:
        with action:
            st.button(
                "Remove",
                key=remove_key,
                type="tertiary",
                icon=":material/close:",
                on_click=on_remove,
            )


def _render_builtin_thumbnails(images: Sequence[Image.Image]) -> None:
    # Each size shares the smaller collection's prefix, so preview the end instead.
    _render_thumbnails(images[-THUMBNAIL_LIMIT:], total=len(images))


def _render_thumbnails(images: Sequence[Image.Image], *, total: int | None = None) -> None:
    if not images:
        st.markdown(
            '<div class="ic-empty">Images you add appear here</div>',
            unsafe_allow_html=True,
        )
        return
    shown = images[:THUMBNAIL_LIMIT]
    st.image([_thumbnail(image) for image in shown], width=THUMBNAIL_WIDTH)
    count = len(images) if total is None else total
    caption = _count(count, "image")
    if count > len(shown):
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
            "Add a label and at least two images to each class.",
        )
    try:
        return split_dataset(groups, settings.val_fraction, settings.seed), None
    except DatasetError as exc:
        return None, ("error", str(exc))


def _run_training(
    split: SplitData, settings: Settings, run_id: int, source: str, class_size: str | None
) -> Artifact | None:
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
        image_fingerprints=frozenset(
            image_fingerprint(image) for image in (*split.train_images, *split.val_images)
        ),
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
        inputs=TrainingInputs(
            source=source,
            class_size=class_size,
            images_before_split=len(split.train_images) + len(split.val_images),
            validation_percent=settings.val_percent,
            shuffle=settings.shuffle,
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
    last = artifact.result.history[-1]
    tiles = (
        ("Validation accuracy", f"{last.val_accuracy:.1%}"),
        ("Validation loss", f"{last.val_loss:.3f}"),
        ("Training accuracy", f"{last.train_accuracy:.1%}"),
        ("Total training time", _total_training_time(artifact)),
    )
    _render_metric_tiles(tiles)


def _render_metric_tiles(tiles: Sequence[tuple[str, str]]) -> None:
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


def _render_testing(
    trained: Artifact | None, settings: Settings, *, training_runs: Sequence[Artifact]
) -> None:
    st.subheader("Testing", anchor=TESTING_ANCHOR)
    backend = settings.inference_backend
    precision = settings.precision if backend in COMPUTE_UNITS else "float32"
    runs: tuple[TestingRun, ...] = st.session_state.get(TESTING_RUNS_KEY, ())
    with st.container(key="testing-card"):
        with _section("testing-toolbar"):
            _card_heading("testing-images", "Images")
            source = _source_picker("Testing image source", key="testing-source")
        with _section("testing-images"):
            size = None
            if source == "upload":
                images, complete = _render_testing_uploads(enabled=trained is not None)
            else:
                size = _class_size("testing-class-size")
                images, complete = _render_testing_examples(
                    source, trained, BUILTIN_CLASS_SIZES[size]
                )
        with _section("testing-action"):
            if trained is None:
                st.info("Train a model to test on images.")
            if backend is None:
                st.info("Select CPU or GPU in Settings to test images.")
            # Follows the model selected in Training History; before any run it shows
            # the network the current Training images would produce.
            if trained is not None:
                model_source = _model_source(trained)
                _render_network_diagram(
                    trained.class_names,
                    source=model_source,
                    key="testing-network",
                    highlight="neutral",
                )
            else:
                current = str(st.session_state.get("source", "upload"))
                _render_network_diagram(
                    _diagram_class_names(current),
                    source=current,
                    key="testing-network",
                    highlight="neutral",
                )
            with st.container(horizontal=True, horizontal_alignment="right"):
                clicked = st.button(
                    "Test images",
                    key="test_image",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=not images or not complete or trained is None or backend is None,
                )
            if clicked and trained is not None and backend is not None and complete and images:
                run_id = runs[0].run_id + 1 if runs else 1
                run = _test_images(run_id, trained, source, images, backend, precision, size)
                if run is not None:
                    runs = (run, *runs)[:_RUN_LIMIT]
                    st.session_state[TESTING_RUNS_KEY] = runs
        with _section("testing-history"):
            selected = _render_testing_history(runs, training_runs)
        with _section("testing-results"):
            _card_heading("testing-results", "Results")
            if selected is None:
                st.caption("Predictions appear here after the first successful test.")
            else:
                _render_prediction(selected)


def _render_testing_history(
    runs: Sequence[TestingRun], training_runs: Sequence[Artifact]
) -> TestingRun | None:
    _card_heading("testing-history", "History")
    if not runs:
        st.caption("No testing runs yet. Use Test images to add one.")
        return None

    models = {run.run_id: run for run in training_runs}
    rows = []
    for run in runs:
        training = getattr(run, "model_training", None)
        if training is None and (model := models.get(run.training_run_id)) is not None:
            training = _model_training(model)
        correct, scored = run.score()
        backend = getattr(run, "backend", None)
        rows.append(
            {
                "Run": run.run_id,
                "Test accuracy": _labeled_accuracy(correct, scored),
                "Total testing time": _total_testing_time(run),
                "Testing hardware": (
                    "CPU + GPU + Neural Engine"
                    if backend == "ALL"
                    else INFERENCE_LABELS.get(backend)
                    if backend is not None
                    else None
                ),
                "Testing precision": getattr(run, "precision", None),
                "Model training run": run.training_run_id,
                "Time per image": _testing_time_per_image(run),
                "Testing image source": SOURCE_LABELS[run.source],
                "Testing class size": getattr(run, "class_size", None),
                "Images tested": len(run.predictions),
                "Images scored": scored,
                **_training_settings(training, legacy_mode=getattr(run, "training_model", None)),
                "Training hardware": training.hardware if training else None,
                "Training precision": "float32",
                **_training_dataset(training.inputs if training else None),
            }
        )
    row = _history_row(f"testing-history-table-{runs[0].run_id}", rows)
    selected = runs[row]
    target = selected.training_run_id
    if target in models:
        st.button(
            f"View training run {target}",
            key="view-model-training-run",
            type="tertiary",
            icon=":material/arrow_upward:",
            on_click=_open_training_run,
            args=(training_runs[0].run_id, target),
        )
    else:
        st.caption(f"Training run {target} is no longer in Training History.")
    return selected


def _render_testing_examples(
    source: str, trained: Artifact | None, images_per_class: int
) -> tuple[list[TestingImage], bool]:
    try:
        candidates = (
            _cached_fruit_image_groups(testing=True)
            if source == "fruits"
            else _scene_image_groups(testing=True)
        )
    except (DatasetError, RuntimeError) as exc:
        st.error(str(exc))
        return [], False
    groups = select_test_groups(
        candidates,
        trained.image_fingerprints if trained is not None else frozenset(),
        images_per_class=images_per_class,
    )
    images: list[TestingImage] = []
    for group_index, group in enumerate(groups, start=1):
        with st.container(border=True, key=f"class_card_test_{source}_{group_index}"):
            _card_header(f"Set {group_index}")
            fields, previews = st.columns(CARD_COLUMNS, gap="medium")
            fields.text_input(
                _TEST_CLASS_LABEL,
                value=group.label,
                key=f"test-label-{source}-{group_index}",
                disabled=True,
            )
            with previews:
                _render_builtin_thumbnails(group.images)
                if len(group.images) < images_per_class:
                    st.caption(
                        f"{len(group.images)} of {images_per_class} unseen examples available "
                        "after excluding copies from training and validation."
                    )
        images.extend(
            TestingImage(f"{group.label} {index}", group.label, group.label, image)
            for index, image in enumerate(group.images, start=1)
        )
    complete = all(len(group.images) == images_per_class for group in groups)
    if not complete:
        st.warning(
            "There aren't enough unseen images for this Class Size. "
            "Choose a smaller size or another image source."
        )
    return images, complete


def _add_test_set() -> None:
    set_id = st.session_state.next_test_set_id
    st.session_state.test_set_ids = [*st.session_state.test_set_ids, set_id]
    st.session_state.next_test_set_id = set_id + 1


def _remove_test_set(set_id: int) -> None:
    st.session_state.test_set_ids = [
        item for item in st.session_state.test_set_ids if item != set_id
    ]


def _render_testing_uploads(*, enabled: bool) -> tuple[list[TestingImage], bool]:
    if "test_set_ids" not in st.session_state:
        st.session_state.test_set_ids = [1]
        st.session_state.next_test_set_id = 2
    st.caption("Leave a label blank for predictions without scoring.")
    images: list[TestingImage] = []
    complete = True
    for position, set_id in enumerate(st.session_state.test_set_ids, start=1):
        group = f"Set {position}"
        with st.container(border=True, key=f"class_card_test_upload_{set_id}"):
            _card_header(
                group,
                remove_key=f"remove_test_{set_id}",
                on_remove=partial(_remove_test_set, set_id),
            )
            fields, previews = st.columns(CARD_COLUMNS, gap="medium")
            with fields:
                expected = st.text_input(
                    _TEST_CLASS_LABEL, key=f"test-label-{set_id}", disabled=not enabled
                ).strip()
                uploads = st.file_uploader(
                    f"Images for {group}",
                    type=UPLOAD_TYPES,
                    accept_multiple_files=True,
                    key=f"test-files-{set_id}",
                    disabled=not enabled,
                )
            items = [
                TestingImage(upload.name, group, expected or None, upload) for upload in uploads
            ]
            with previews:
                thumbnails: list[Image.Image] = []
                for item in items[:THUMBNAIL_LIMIT]:
                    try:
                        thumbnails.append(_thumbnail(item.open()))
                    except DatasetError as exc:
                        st.error(str(exc))
                        complete = False
                _render_thumbnails(thumbnails, total=len(items))
            images.extend(items)
    st.button("Add set", key="add-test-set", icon=":material/add:", on_click=_add_test_set)
    return images, complete


@contextmanager
def _testing_predictor(
    artifact: Artifact, backend: str, precision: Precision
) -> Iterator[Callable[[Image.Image], Sequence[float]]]:
    if backend in COMPUTE_UNITS:
        key = (artifact.run_id, precision)
        exported = st.session_state.get("coreml_exports", {}).get(key)
        if exported is None:
            cache = st.session_state.setdefault("testing_coreml_exports", {})
            exported = cache.get(key)
            if exported is None:
                exported = export_model(
                    artifact.model, artifact.class_names, (), precision, verify=False
                )
                cache.clear()
                cache[key] = exported
        with coreml_predictor(exported, artifact.class_names, backend) as predict:
            yield predict
        return

    model = artifact.model if artifact.device == backend else deepcopy(artifact.model).to(backend)

    def predict(image: Image.Image) -> Sequence[float]:
        (scores,) = predict_batch_probabilities(model, image_to_model_input(image), backend)
        return scores

    yield predict


def _testing_preview(image: Image.Image) -> bytes:
    if max(image.size) > TEST_PREVIEW_WIDTH:
        image = ImageOps.contain(image, (TEST_PREVIEW_WIDTH, TEST_PREVIEW_WIDTH))
    with BytesIO() as data:
        image.save(data, format="PNG")
        return data.getvalue()


def _test_images(
    run_id: int,
    artifact: Artifact,
    source: str,
    inputs: Sequence[TestingImage],
    backend: str,
    precision: Precision,
    class_size: str | None,
) -> TestingRun | None:
    started = perf_counter()
    progress = st.progress(0.0, text="Preparing the model and warming up...")
    predictions: list[TestingPrediction] = []
    prediction_seconds = 0.0
    try:
        with _testing_predictor(artifact, backend, precision) as predict:
            sample = inputs[0].open()
            for _ in range(WARMUP_RUNS):
                predict(sample)

            for tested, item in enumerate(inputs, start=1):
                prediction_started = perf_counter()
                image = item.open()
                probabilities = tuple(predict(image))
                prediction_seconds += perf_counter() - prediction_started
                if len(probabilities) != len(artifact.class_names):
                    raise TrainingError(
                        "The saved model does not match these classes. Train again."
                    )
                predictions.append(
                    TestingPrediction(
                        item.filename,
                        item.group,
                        item.expected,
                        _testing_preview(image),
                        probabilities,
                    )
                )
                if tested % _TEST_PROGRESS_INTERVAL == 0 or tested == len(inputs):
                    progress.progress(
                        tested / len(inputs), text=f"Tested {tested} of {len(inputs)} images."
                    )
        elapsed_seconds = perf_counter() - started
    except UserFacingError as exc:
        st.error(str(exc))
        return None
    except (RuntimeError, ValueError, OSError) as exc:
        st.error(f"Could not test images on {INFERENCE_LABELS[backend]}. ({exc})")
        return None
    finally:
        progress.empty()
    return TestingRun(
        run_id,
        artifact.run_id,
        source,
        artifact.class_names,
        tuple(predictions),
        elapsed_seconds,
        prediction_seconds,
        backend,
        precision,
        class_size,
        model_training=_model_training(artifact),
    )


def _format_total_time(seconds: float | None) -> str:
    return f"{seconds:.2f} s" if seconds is not None else "—"


def _total_training_time(run: Artifact) -> str:
    seconds = sum(epoch.train_seconds + epoch.val_seconds for epoch in run.result.history)
    return _format_total_time(seconds if seconds > 0 else None)


def _total_testing_time(run: TestingRun) -> str:
    return _format_total_time(getattr(run, "elapsed_seconds", None))


def _testing_time_per_image(run: TestingRun) -> str:
    seconds = getattr(run, "prediction_seconds", None)
    return f"{1000 * seconds / len(run.predictions):.2f} ms" if seconds is not None else "—"


def _labeled_accuracy(correct: int, labeled: int) -> str:
    return f"{correct / labeled:.1%}" if labeled else "—"


def _render_prediction(run: TestingRun) -> None:
    count = len(run.predictions)
    correct, labeled = run.score()
    confidence = sum(item.probabilities[item.winner] for item in run.predictions) / count
    _render_metric_tiles(
        (
            ("Test accuracy", _labeled_accuracy(correct, labeled)),
            ("Average confidence", f"{confidence:.1%}"),
            ("Time per image", _testing_time_per_image(run)),
            ("Total testing time", _total_testing_time(run)),
        )
    )
    if not labeled:
        st.caption("No expected classes provided; showing predictions without accuracy.")
    index = 0
    if count > 1:
        by_class: dict[str, list[int]] = {}
        for i, item in enumerate(run.predictions):
            by_class.setdefault((item.expected or "").casefold(), []).append(i)

        def class_label(key: str) -> str:
            if not key:
                return "Unlabeled"
            indices = by_class[key]
            return f"{run.predictions[indices[0]].expected} ({len(indices)})"

        selected_class = st.selectbox(
            "Class",
            list(by_class),
            format_func=class_label,
            key=f"testing-result-class-{run.run_id}",
            disabled=len(by_class) == 1,
        )
        assert selected_class is not None
        indices = by_class[selected_class]
        image_number = 1
        if len(indices) > 1:
            image_number = st.slider(
                "Image result",
                min_value=1,
                max_value=len(indices),
                key=f"testing-result-slider-{run.run_id}-{indices[0]}",
                label_visibility="collapsed",
            )
        index = indices[image_number - 1]
    prediction = run.predictions[index]
    left, right = st.columns(2)
    with left, st.container(key="prediction-result"):
        st.image(prediction.preview, width="stretch", caption=prediction.filename)
        if prediction.expected is not None:
            st.text_input(
                _TEST_CLASS_LABEL,
                value=prediction.expected,
                key=f"testing-result-expected-{run.run_id}-{index}",
                disabled=True,
            )
        st.text_input(
            "Class predicted",
            value=run.class_names[prediction.winner],
            key=f"testing-result-predicted-{run.run_id}-{index}",
            disabled=True,
        )
    with right, BytesIO() as data:
        figure = plot_probabilities(run.class_names, prediction.probabilities)
        figure.savefig(data, format="png")
        plt.close(figure)
        st.image(data.getvalue(), width="stretch", caption="Softmax share (%)")
        st.metric(
            "Confidence",
            f"{prediction.probabilities[prediction.winner]:.1%}",
            border=True,
            height="stretch",
        )


def _show_figure(figure: Figure) -> None:
    st.pyplot(figure)
    plt.close(figure)
