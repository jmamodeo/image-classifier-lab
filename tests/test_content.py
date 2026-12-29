"""The teaching text ships as data files and renders with the code's numbers."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from string import Formatter

import pytest

from app import curriculum, explanations
from app.content_files import CONTENT_DIR, fill, read_toml, read_toml_dir
from app.training import DEFAULT_LEARNING_RATE, LEARNING_RATES

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\{[a-z_]+\}")


def _fields(text: str) -> set[str]:
    return {field for _literal, field, _spec, _conv in Formatter().parse(text) if field}


def _texts(value: object) -> list[str]:
    """Every string in a parsed content file."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    return []


def test_content_folder_ships_inside_the_package() -> None:
    assert CONTENT_DIR.joinpath("concepts.toml").is_file()
    names = sorted(item.name for item in CONTENT_DIR.joinpath("lessons").iterdir())
    assert [name for name in names if name.endswith(".toml")] == [
        f"{section.number:02d}-{section.key}.toml" for section in curriculum.SECTIONS
    ]
    assert CONTENT_DIR.joinpath("README.md").is_file()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = project["tool"]["setuptools"]["package-data"]["app"]
    assert "content/**/*.toml" in package_data


def test_lessons_load_in_file_order() -> None:
    records = read_toml_dir("lessons")
    assert [record["number"] for record in records] == list(range(1, len(records) + 1))
    assert [record["key"] for record in records] == [s.key for s in curriculum.SECTIONS]


def test_every_placeholder_has_a_value_and_every_value_is_used() -> None:
    lesson_fields = {
        field
        for record in read_toml_dir("lessons")
        for text in _texts(record)
        for field in _fields(text)
    }
    concept_fields = {
        field for text in _texts(read_toml("concepts.toml")) for field in _fields(text)
    }
    assert lesson_fields == set(curriculum.placeholder_values())
    assert concept_fields == set(explanations.placeholder_values())


def test_rendered_text_has_no_placeholders_left() -> None:
    rendered = [
        text
        for section in curriculum.SECTIONS
        for text in (
            section.short,
            section.title,
            section.summary,
            *(
                part
                for block in (*section.blocks, section.investigation)
                for part in (block.heading, *block.paragraphs)
            ),
        )
    ]
    rendered += [
        text
        for concept in explanations.CONCEPTS.values()
        for text in (concept.title, concept.summary, concept.body)
    ]
    assert rendered
    assert not [text for text in rendered if PLACEHOLDER.search(text)]
    investigation = curriculum.SECTION_BY_KEY["learning"].investigation
    for rate in (LEARNING_RATES[0], DEFAULT_LEARNING_RATE, LEARNING_RATES[-1]):
        assert f"{rate:.4g}" in " ".join(investigation.paragraphs)


def test_concept_bodies_join_paragraphs_with_blank_lines() -> None:
    record = read_toml("concepts.toml")["transfer_learning"]
    body = explanations.CONCEPTS["transfer_learning"].body
    assert body.split("\n\n") == record["body"]
    assert list(explanations.CONCEPTS) == list(explanations.CONCEPT_ORDER)


def test_fill_uses_the_values_it_is_given() -> None:
    assert fill("{image_size} px", {"image_size": 96}) == "96 px"
    assert fill("no placeholders", {}) == "no placeholders"


@pytest.mark.parametrize("template", ["{missing}", "{image_size:>5}", "{image_size!r}"])
def test_fill_rejects_unknown_or_formatted_placeholders(template: str) -> None:
    with pytest.raises(ValueError, match="unknown placeholder"):
        fill(template, {"image_size": 96})


SIDEBAR_HELP = (
    "hardware_training",
    "hardware_testing",
    "hardware_precision",
    "transfer_learning",
    "learning_rate",
    "batch_size",
    "epochs",
    "validation",
    "shuffle",
    "augmentation",
    "seed",
)


@pytest.mark.parametrize("key", SIDEBAR_HELP)
def test_sidebar_help_is_a_short_micro_lesson(key: str) -> None:
    summary = explanations.CONCEPTS[key].summary
    words = summary.split()
    assert 40 <= len(words) <= 100, len(words)
    assert summary.count(". ") >= 2
    assert not re.search(r"Lesson \d", summary)
