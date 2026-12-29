"""Short explanations shown next to the controls.

Each concept has a summary, shown as the control's "?" help tooltip, and most
have a longer body. The text lives in ``app/content/concepts.toml``, with
one paragraph per list item in ``body``. Numbers that the code also uses are
written there as placeholders and filled in from those constants so the prose
cannot drift from the implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.content_files import fill, read_toml
from app.data import FLIP_PROBABILITY, MAX_ROTATION_DEGREES, MIN_IMAGES_PER_CLASS
from app.training import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_VAL_PERCENT,
    MAX_EPOCHS,
    MIN_BATCH_SIZE,
)


@dataclass(frozen=True)
class Concept:
    """One idea the app is trying to make visible."""

    title: str
    summary: str
    body: str


def placeholder_values() -> dict[str, object]:
    """Values for the ``{name}`` placeholders in ``concepts.toml``."""
    return {
        "flip_percent": f"{FLIP_PROBABILITY:.0%}",
        "rotation_degrees": f"{MAX_ROTATION_DEGREES:g}",
        "min_batch_size": MIN_BATCH_SIZE,
        "min_images_per_class": MIN_IMAGES_PER_CLASS,
        "default_learning_rate": f"{DEFAULT_LEARNING_RATE:.4g}",
        "default_batch_size": DEFAULT_BATCH_SIZE,
        "default_epochs": DEFAULT_EPOCHS,
        "max_epochs": MAX_EPOCHS,
        "default_val_percent": DEFAULT_VAL_PERCENT,
    }


def _build() -> dict[str, Concept]:
    values = placeholder_values()
    return {
        key: Concept(
            title=fill(record["title"], values),
            summary=fill(record["summary"], values),
            # The hardware controls have only a tooltip, so they carry no body.
            body="\n\n".join(fill(text, values) for text in record.get("body", [])),
        )
        for key, record in read_toml("concepts.toml").items()
    }


CONCEPTS: dict[str, Concept] = _build()
CONCEPT_ORDER: tuple[str, ...] = (
    "hardware_training",
    "hardware_testing",
    "hardware_precision",
    "transfer_learning",
    "learning_rate",
    "batch_size",
    "epochs",
    "validation",
    "overfitting",
    "augmentation",
    "confidence",
    "seed",
    "shuffle",
)
