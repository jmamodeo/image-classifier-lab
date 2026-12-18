"""Each lesson starts with a question and ends with an investigation in the lab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from image_classifier_lab.content_files import fill, read_toml_dir
from image_classifier_lab.examples import BUILTIN_CLASS_SIZES
from image_classifier_lab.training import (
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    LEARNING_RATES,
    MIN_BATCH_SIZE,
)

COMPARISON_BATCH = 8


@dataclass(frozen=True)
class Block:
    heading: str
    paragraphs: tuple[str, ...]
    visual: str = ""


@dataclass(frozen=True)
class Section:
    key: str
    number: int
    short: str
    title: str
    question: str
    blocks: tuple[Block, ...]
    investigation: Block


def placeholder_values() -> dict[str, object]:
    return {
        "lowest_learning_rate": f"{LEARNING_RATES[0]:.4g}",
        "default_learning_rate": f"{DEFAULT_LEARNING_RATE:.4g}",
        "highest_learning_rate": f"{LEARNING_RATES[-1]:.4g}",
        "default_epochs": DEFAULT_EPOCHS,
        "large_class": BUILTIN_CLASS_SIZES["Large"],
        "min_batch_size": MIN_BATCH_SIZE,
        "comparison_batch": COMPARISON_BATCH,
    }


def _block(record: dict[str, Any], values: dict[str, object]) -> Block:
    return Block(
        heading=fill(record["heading"], values),
        paragraphs=tuple(fill(text, values) for text in record["paragraphs"]),
        visual=record.get("visual", ""),
    )


def _section(record: dict[str, Any], values: dict[str, object]) -> Section:
    return Section(
        key=record["key"],
        number=record["number"],
        short=fill(record["short"], values),
        title=fill(record["title"], values),
        question=fill(record["question"], values),
        blocks=tuple(_block(block, values) for block in record["blocks"]),
        investigation=_block(record["investigation"], values),
    )


SECTIONS = tuple(_section(record, placeholder_values()) for record in read_toml_dir("lessons"))
SECTION_BY_KEY = {section.key: section for section in SECTIONS}


def visual_names() -> frozenset[str]:
    return frozenset(
        block.visual
        for section in SECTIONS
        for block in (*section.blocks, section.investigation)
        if block.visual
    )
