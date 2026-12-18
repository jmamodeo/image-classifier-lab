"""Lesson illustrations. Figures of a run use the observations supplied by the reader."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Ellipse, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter
from PIL import Image

from image_classifier_lab.demos import (
    EYE_LENS_X,
    EYE_SCENE_HALF,
    EYE_SCENE_X,
    VERTICAL_EDGE,
    convolve_valid,
    neuron,
    rearrange,
    schematic_eye,
    softmax,
)
from image_classifier_lab.observations import RunTrace
from image_classifier_lab.plots import QUIET_COLOR, TRAIN_COLOR, VAL_COLOR

_INK = "#17202A"
_PALE = "#E7EEF5"
_GOLD = "#F6BD4D"


def _panel(height: float = 2.6) -> tuple[Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=(9, height), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(labelsize=10)
    return figure, axis


def _pictures(count: int, height: float = 2.6) -> tuple[Figure, list[plt.Axes]]:
    figure, axes = plt.subplots(1, count, figsize=(9, height), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    for axis in axes:
        axis.axis("off")
    return figure, list(axes)


def _pulses(axis: plt.Axes, x: float, y: float, count: int, width: float) -> None:
    axis.hlines(y, x, x + width, color=QUIET_COLOR, lw=1)
    ticks = [x + (index + 0.5) * width / count for index in range(count)]
    axis.vlines(ticks, y - 0.17, y + 0.17, color=TRAIN_COLOR, lw=2)
    axis.text(x + width + 0.25, y, str(count), va="center", color=_INK, fontsize=12)


def plot_light(position: int, counts: Sequence[int]) -> Figure:
    """Trace light from one of three positions on a card, then illustrate three pulse trains."""
    eye = schematic_eye()
    figure, axis = _panel(2.5)
    axis.axis("off")
    axis.set_aspect("equal")
    axis.set_xlim(-2, 17)
    axis.set_ylim(-2.4, 2.7)
    axis.text(EYE_SCENE_X, 2, "On the card", ha="center")
    axis.add_patch(Rectangle((EYE_SCENE_X - 0.4, -1.65), 0.8, 3.3, facecolor=TRAIN_COLOR))
    height = (1 - position) * EYE_SCENE_HALF
    axis.add_patch(Circle((EYE_SCENE_X, height), 0.26, color=_GOLD, zorder=3))
    axis.add_patch(Circle((eye.center_x, 0), eye.radius, fc="#F6F8FA", ec=TRAIN_COLOR))
    axis.add_patch(Ellipse((EYE_LENS_X, 0), 0.5, 1.6, fc=_PALE, ec=TRAIN_COLOR))
    axis.add_patch(
        Arc(
            (eye.center_x, 0),
            2 * eye.radius,
            2 * eye.radius,
            theta1=-56,
            theta2=56,
            lw=4,
            color=VAL_COLOR,
        )
    )
    axis.text(eye.center_x, 2, "In the eye", ha="center")
    axis.text(eye.image_x + 0.1, -2, "Retina", ha="center", color=_INK)
    focus = (
        eye.center_x + eye.radius if position == 1 else eye.image_x,
        (1 - position) * eye.image_half,
    )
    for top, bottom in zip(eye.rays[:2], eye.rays[2:], strict=True):
        points = [
            (x, upper + (lower - upper) * position / 2)
            for (x, upper), (_, lower) in zip(top.points[:-1], bottom.points[:-1], strict=True)
        ]
        points.append(focus)
        axis.plot(*zip(*points, strict=True), color="#B5760B", lw=1.6)
    axis.plot(*focus, "o", color=_GOLD, mec=_INK)
    axis.text(13.1, 2, "Pulses in the same interval", ha="center")
    for row, count in enumerate(counts):
        y = 1.05 - row * 1.05
        axis.text(11.4, y, ("Top", "Middle", "Bottom")[row], ha="right", va="center")
        _pulses(axis, 11.8, y, count, 3.2)
    return figure


def plot_tiles(values: Sequence[int], numbers: bool) -> Figure:
    figure, axes = _pictures(2, 2.45)
    for axis, title, cells in zip(
        axes, ("At the start", "Now"), (rearrange(0), values), strict=True
    ):
        axis.set_title(title, color=_INK)
        axis.set_aspect("equal")
        axis.set_xlim(0, 3)
        axis.set_ylim(3, 0)
        for index, value in enumerate(cells):
            y, x = divmod(index, 3)
            color = TRAIN_COLOR if value and not numbers else _PALE
            axis.add_patch(Rectangle((x, y), 1, 1, fc=color, ec="white", lw=2))
            if numbers:
                axis.text(
                    x + 0.5, y + 0.5, str(value), ha="center", va="center", color=_INK, fontsize=17
                )
    return figure


def plot_pixel(
    image: Image.Image, origin: tuple[int, int], index: int, channels: Sequence[str]
) -> Figure:
    figure, (whole, patch, combined) = _pictures(3)
    top, left = origin
    whole.imshow(image)
    whole.add_patch(Rectangle((left - 0.5, top - 0.5), 8, 8, fill=False, ec=_INK, lw=2))
    whole.set_title("Find the little box")
    patch.imshow(image.crop((left, top, left + 8, top + 8)), interpolation="nearest")
    row, col = divmod(index, 8)
    for color, width in ((_INK, 4), ("white", 2)):
        patch.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, ec=color, lw=width))
    patch.set_title("One pixel up close")
    off = Image.new("L", image.size)
    colors = ("Red", "Green", "Blue")
    planes = [
        plane if name in channels else off
        for name, plane in zip(colors, image.split(), strict=True)
    ]
    combined.imshow(Image.merge("RGB", planes))
    combined.set_title(" + ".join(channels) or "No light")
    return figure


def plot_messages(inputs: Sequence[int], response: int) -> Figure:
    figure, axis = _panel(2.1)
    axis.axis("off")
    axis.set_xlim(0, 15)
    axis.set_ylim(-1.7, 1.7)
    for index, count in enumerate(inputs):
        y = 1 - index
        axis.text(0.1, y, ("Encourage", "Encourage", "Hold back")[index], va="center")
        _pulses(axis, 2.4, y, count, 3.5)
        axis.annotate(
            "",
            xy=(8.65, y * 0.25),
            xytext=(6.6, y),
            arrowprops={"arrowstyle": "->" if index < 2 else "-[", "color": _INK},
        )
    axis.add_patch(Ellipse((9.15, 0), 1.05, 1.05, fc=_PALE, ec=TRAIN_COLOR, lw=1.5))
    axis.text(9.15, -1.15, "One cell", ha="center")
    axis.text(12.35, 1, "One possible response", ha="center")
    _pulses(axis, 10.2, 0, response, 3.7)
    return figure


def plot_neuron(inputs: Sequence[float], weights: Sequence[float], bias: float) -> Figure:
    parts, total = neuron(inputs, weights, bias)
    figure, axis = _panel()
    bars = axis.bar(
        ["First", "Middle", "Last", "Score"],
        [*parts, total],
        color=[TRAIN_COLOR] * 3 + [VAL_COLOR],
        width=0.56,
    )
    axis.bar_label(bars, padding=4, color=_INK, fontsize=12)
    axis.axhline(0, color=_INK, lw=1)
    axis.set_ylim(-5.5, 8)
    axis.set_title("How much each input adds or takes away")
    return figure


def plot_window(image: Image.Image, box: tuple[int, int, int, int]) -> Figure:
    figure, (card, zoom) = _pictures(2)
    view = image.crop(box)
    mask = Image.new("RGB", image.size, TRAIN_COLOR)
    mask.paste(view, box)
    card.imshow(mask)
    card.set_title("Through the card")
    zoom.imshow(view, interpolation="nearest")
    zoom.set_title("The part you can see")
    return figure


def plot_edge(image: Sequence[Sequence[float]], top: int, left: int) -> Figure:
    figure, (scene, window, response) = _pictures(3)
    scene.imshow(image, cmap="gray", vmin=0, vmax=255)
    scene.add_patch(Rectangle((left - 0.5, top - 0.5), 3, 3, fill=False, ec=VAL_COLOR, lw=2))
    scene.set_title("Move the window")
    patch = [row[left : left + 3] for row in image[top : top + 3]]
    window.imshow(patch, cmap="gray", vmin=0, vmax=255)
    window.set_title("Inside the window")
    response.imshow(convolve_valid(image, VERTICAL_EDGE), vmin=0, vmax=4 * 255, cmap="Blues")
    response.scatter([left], [top], s=80, facecolors="none", edgecolors=VAL_COLOR, linewidths=2)
    response.set_title("Where it responds")
    return figure


def plot_layers(
    image: Image.Image, weights: torch.Tensor, early: torch.Tensor, later: torch.Tensor
) -> Figure:
    figure, axes = _pictures(4, 2.4)
    axes[0].imshow(image)
    axes[0].set_title("Saved picture")
    scaled = (weights - weights.min()) / (weights.max() - weights.min()).clamp_min(1e-8)
    axes[1].imshow(scaled.permute(1, 2, 0).numpy(), interpolation="nearest")
    axes[1].set_title("Early filter")
    for axis, data, title in zip(
        axes[2:], (early, later), ("Its response", "A later map"), strict=True
    ):
        axis.imshow(data.numpy(), cmap="magma", interpolation="nearest")
        axis.set_title(title)
    return figure


def plot_throws(landings: Sequence[float]) -> Figure:
    figure, axis = _panel(2.5)
    axis.axvspan(9.7, 10.3, color=_PALE)
    axis.axvline(10, color=TRAIN_COLOR, linestyle="--")
    turns = range(1, len(landings) + 1)
    axis.scatter(landings, turns, s=110, c=VAL_COLOR, edgecolor=_INK)
    axis.set_yticks(list(turns), [f"Throw {turn}" for turn in turns])
    axis.set_ylim(len(landings) + 0.6, 0.4)
    axis.set_xlim(2, 18)
    axis.set_xticks([4, 10, 16], ["Short", "Basket", "Too far"])
    axis.set_title("Where each throw lands")
    return figure


def plot_batch(drawings: Sequence[tuple[Image.Image, str]], held_out: Image.Image) -> Figure:
    figure, axes = _pictures(len(drawings) + 1, 1.9)
    for axis, (image, label) in zip(axes[:-1], drawings, strict=True):
        axis.imshow(image)
        axis.set_title(label)
    axes[-1].imshow(held_out, alpha=0.45)
    axes[-1].set_title("Set aside")
    return figure


def plot_views(image: Image.Image, view: Image.Image, another: Image.Image) -> Figure:
    figure, axes = _pictures(3)
    for axis, drawing, title in zip(
        axes,
        (image, view, another),
        ("One drawing", "A new view of it", "A different drawing"),
        strict=True,
    ):
        axis.imshow(drawing)
        axis.set_title(title)
    return figure


def _bird(axis: plt.Axes, body: str, wing: str, *, stripe: bool, flying: bool) -> None:
    """A field-guide sketch, not a classifier input."""
    axis.set_aspect("equal")
    axis.set_xlim(-2, 2)
    axis.set_ylim(-1.35, 1.45)
    if not flying:
        axis.plot([-1.9, 1.9], [-1.1, -0.87], color="#785A40", lw=5, solid_capstyle="round")
        for x in (-0.33, 0.15):
            axis.plot([x, x + 0.12], [-0.95, -0.42], color=_INK, lw=2, zorder=0)
    axis.add_patch(
        Polygon([(-0.65, 0.15), (-1.86, -0.21), (-1.7, -0.61), (-0.44, -0.26)], color=wing)
    )
    axis.add_patch(Ellipse((0, -0.03), 2.22, 1.33, angle=13, color=body))
    axis.add_patch(Circle((0.9, 0.53), 0.61, color=body))
    axis.add_patch(Polygon([(1.42, 0.62), (1.95, 0.48), (1.4, 0.38)], color="#BA7224"))
    if flying:
        axis.add_patch(
            Polygon([(-0.8, 0.04), (-1.36, 1.4), (0.05, 0.74), (0.32, 0.11)], color=wing)
        )
    else:
        axis.add_patch(Ellipse((-0.34, 0.02), 1.59, 0.77, angle=17, color=wing))
    if stripe:
        axis.plot([0.32, 1.34], [0.74, 0.89], color="#FFF5C8", lw=4, solid_capstyle="round")
    axis.add_patch(Circle((1.1, 0.61), 0.097, fc=_INK, ec="white", lw=0.8))


def plot_sightings(stage: int) -> Figure:
    figure, (first, second) = _pictures(2, 2.65)
    _bird(first, "#AC7D58", "#684937", stripe=False, flying=False)
    first.set_title("A familiar visitor")
    _bird(
        second,
        "#719CA9" if stage == 0 else "#AC7D58",
        "#345672" if stage == 0 else "#684937",
        stripe=stage > 0,
        flying=stage == 0,
    )
    second.set_title("Another bird" if stage == 0 else "A new visitor")
    if stage == 2:
        second.annotate(
            "Pale stripe",
            xy=(0.85, 0.86),
            xytext=(-1.65, 1.04),
            arrowprops={"arrowstyle": "->", "color": _INK},
            color=_INK,
        )
    return figure


def plot_modes() -> Figure:
    figure, axis = _panel(1.9)
    axis.axis("off")
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 2.6)
    for row, mode in enumerate(("From Scratch", "Pretrained")):
        axis.text(0, row + 0.48, mode, va="center", color=_INK, fontsize=12)
        for left, width, fixed in ((2.2, 5.4, row == 1), (8.1, 3.8, False)):
            axis.add_patch(
                Rectangle((left, row + 0.13), width, 0.7, fc=_PALE if fixed else TRAIN_COLOR)
            )
            axis.text(
                left + width / 2,
                row + 0.48,
                "Stays fixed" if fixed else "Can change",
                ha="center",
                va="center",
                color=_INK if fixed else "white",
                fontsize=12,
            )
    axis.text(4.9, 2.17, "Earlier layers", ha="center", color=_INK)
    axis.text(10, 2.17, "New last layer", ha="center", color=_INK)
    return figure


def plot_latest(runs: Sequence[RunTrace]) -> Figure:
    """Keep each run's own pass times, even when the two runs have different lengths."""
    figure, axis = _panel(3.6)
    for run, color, style in zip(runs, (TRAIN_COLOR, VAL_COLOR), ("o-", "s--"), strict=True):
        axis.plot(
            run.seconds,
            [row.val_accuracy for row in run.history],
            style,
            label=run.label,
            color=color,
            linewidth=2,
            markersize=5 if style == "o-" else 9,
            markerfacecolor=color if style == "o-" else "none",
            markeredgewidth=1.5,
        )
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=_PALE)
    axis.set_xlabel("Recorded time so far (seconds)")
    axis.set_ylabel("Validation accuracy")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_ylim(-0.025, 1.025)
    axis.set_xlim(left=0)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=11)
    return figure


def plot_softmax(scores: Sequence[float]) -> Figure:
    labels = ("Circle", "Square", "Triangle")
    shares = softmax(scores)
    figure, axis = _panel(2.15)
    bars = axis.barh(labels, shares, color=TRAIN_COLOR, height=0.6)
    axis.bar_label(bars, labels=[f"{value:.1%}" for value in shares], padding=4, fontsize=11)
    axis.set_xlim(0, 1.13)
    axis.invert_yaxis()
    axis.xaxis.set_visible(False)
    axis.spines["bottom"].set_visible(False)
    axis.set_title("How the three names share 100%")
    return figure


def plot_memory_parts(weights: int, outputs: int) -> Figure:
    figure, axis = _panel(1.95)
    axis.barh(
        ["Weights", "Layer outputs added up"],
        [weights / 1024**2, outputs / 1024**2],
        color=(TRAIN_COLOR, VAL_COLOR),
        height=0.6,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Size in MiB")
    axis.set_title("Room for the weights and for the results along the way")
    return figure
