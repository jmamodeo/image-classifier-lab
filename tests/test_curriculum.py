"""The path from seeing a picture to comparing real training runs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

from image_classifier_lab.curriculum import SECTIONS
from image_classifier_lab.diagrams import plot_latest
from image_classifier_lab.lesson_ui import renderers_cover_the_lessons
from image_classifier_lab.model import LearningMode
from image_classifier_lab.observations import RunTrace
from image_classifier_lab.training import EpochMetrics


def test_eight_questions_lead_to_eight_lab_investigations() -> None:
    assert [section.number for section in SECTIONS] == list(range(1, 9))
    assert [section.key for section in SECTIONS] == [
        "images",
        "neuron",
        "convolutions",
        "learning",
        "dynamics",
        "transfer",
        "evaluation",
        "hardware",
    ]
    assert renderers_cover_the_lessons()
    for section in SECTIONS:
        assert section.question.endswith("?")
        assert 1 <= len(section.blocks) <= 2
        assert all(block.paragraphs and block.visual for block in section.blocks)
        assert section.investigation.heading and section.investigation.paragraphs
        assert any(
            "Training" in paragraph or "Testing" in paragraph
            for paragraph in section.investigation.paragraphs
        )


def test_first_run_uses_shapes_and_the_first_mode_change_comes_after_practice() -> None:
    endings = [" ".join(section.investigation.paragraphs) for section in SECTIONS]
    assert "Built-in shapes" in endings[0] and "Train model" not in endings[0]
    assert all(
        term in endings[1] for term in ("Built-in shapes", "Small", "Pretrained", "Train model")
    )
    assert not any("From Scratch" in text for text in endings[:5])
    assert "Built-in images" in endings[5] and "Large" in endings[5]
    assert endings[5].index("Pretrained") < endings[5].index("From Scratch")


@pytest.mark.parametrize("mode", list(LearningMode))
def test_comparison_keeps_both_clocks_even_for_same_mode_or_unequal_runs(
    mode: LearningMode,
) -> None:
    latest = RunTrace(
        9,
        mode,
        (
            EpochMetrics(1, 2.0, 0.3, 1.2, 0.4, 1.5, 0.5),
            EpochMetrics(2, 1.0, 0.6, 0.8, 0.7, 1.0, 0.25),
        ),
    )
    previous = RunTrace(8, LearningMode.TRANSFER, (EpochMetrics(1, 0.2, 0.9, 0.4, 0.8, 0.7, 0.1),))
    figure = plot_latest((latest, previous))
    try:
        axis = figure.axes[0]
        first, second = axis.lines
        assert first.get_xdata() == pytest.approx([2.0, 3.25])
        assert first.get_ydata() == pytest.approx([0.4, 0.7])
        assert second.get_xdata() == pytest.approx([0.8])
        assert second.get_ydata() == pytest.approx([0.8])
        assert first.get_marker() != second.get_marker()
        assert first.get_linestyle() != second.get_linestyle()
        legend = axis.get_legend()
        assert [entry.get_text() for entry in legend.get_texts()] == [
            f"Run 9 · {mode.title}",
            "Run 8 · Pretrained",
        ]
        figure.canvas.draw()
        assert legend.get_window_extent().ymin >= axis.get_window_extent().ymax
    finally:
        plt.close(figure)
