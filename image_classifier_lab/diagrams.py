"""Figures for the lessons.

Charts that claim a measurement take their numbers from the caller. Sketches
say so in the title. Filter pictures are scaled per filter so a small weight
and a large one are both visible; the caption in the lesson says that.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
from PIL import Image
from torch import nn

from image_classifier_lab.demos import (
    EYE_CORNEA_RADIUS,
    EYE_CORNEA_X,
    EYE_LENS_X,
    EYE_SCENE_HALF,
    EYE_SCENE_X,
    VERTICAL_EDGE,
    convolve_at,
    convolve_valid,
    cross_entropy,
    descent_path,
    neuron,
    schematic_eye,
    softmax,
    toy_loss,
)
from image_classifier_lab.model import LearningMode, create_model
from image_classifier_lab.plots import QUIET_COLOR, TRAIN_COLOR, VAL_COLOR

_EDGE = "#1F4E79"
_INK = "#17202A"
_PALE = "#E7EEF5"
_LIGHT = "#C99A2E"
_RETINA = "#B5536B"
_NERVE = "#D9C58F"
_IRIS = "#7A5C44"
_ROD = "#8C96A3"
_CONES = {"S": "#3D6FB6", "M": "#3E9B5B", "L": "#C9503C"}


def _new(*size: float) -> tuple[Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=size, dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    return figure, axis


def _quiet(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, axis="y", color="#E1E4E8", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=9)


def _panel() -> tuple[Figure, plt.Axes]:
    figure, axis = _new(9.2, 3.4)
    _quiet(axis)
    return figure, axis


def _circle_meet(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
    """Upper meeting point of two circles centered on the x-axis: (center, radius)."""
    (a, r1), (b, r2) = first, second
    x = (r1**2 - r2**2 - a**2 + b**2) / (2 * (b - a))
    return x, math.sqrt(r1**2 - (x - a) ** 2)


def plot_eye(scene: Image.Image) -> Figure:
    """A scene, the eye in cross-section, and the picture on the retina. A schematic."""
    eye = schematic_eye()
    figure, axis = _new(9.2, 3.3)
    axis.set_xlim(-2.9, 13.7)
    axis.set_ylim(-2.2, 2.3)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title("Schematic of the eye. Not to scale.", fontsize=11.5, color=_INK)
    picture = scene.convert("RGB")
    half = EYE_SCENE_HALF
    left = EYE_SCENE_X - 2 * half
    axis.imshow(picture, extent=(left, EYE_SCENE_X, -half, half), zorder=1)
    axis.text(left + half, half + 0.2, "The scene", ha="center", fontsize=10.5, color=_INK)
    axis.add_patch(Circle((-2.5, 1.85), 0.22, facecolor=_LIGHT, edgecolor="none"))
    axis.annotate(
        "",
        xy=(left + 0.35, half - 0.3),
        xytext=(-2.3, 1.62),
        arrowprops={"arrowstyle": "->", "color": _LIGHT, "lw": 1.2, "linestyle": "--"},
    )

    center, radius = eye.center_x, eye.radius
    outer = radius + 0.08
    cornea_center = EYE_CORNEA_X + EYE_CORNEA_RADIUS
    meet_x, meet_y = _circle_meet((center, outer), (cornea_center, EYE_CORNEA_RADIUS))
    eyeball_angle = math.degrees(math.atan2(meet_y, meet_x - center))
    cornea_angle = math.degrees(math.atan2(meet_y, meet_x - cornea_center))
    axis.add_patch(
        Arc(
            (center, 0),
            2 * outer,
            2 * outer,
            theta1=-eyeball_angle,
            theta2=eyeball_angle,
            color=_EDGE,
            lw=1.4,
        )
    )
    axis.add_patch(
        Arc(
            (cornea_center, 0),
            2 * EYE_CORNEA_RADIUS,
            2 * EYE_CORNEA_RADIUS,
            theta1=cornea_angle,
            theta2=360 - cornea_angle,
            color=_EDGE,
            lw=1.4,
        )
    )
    axis.add_patch(
        Arc((center, 0), 2 * radius, 2 * radius, theta1=-100, theta2=100, color=_RETINA, lw=3)
    )
    nerve = math.radians(-45)
    start = (center + radius * math.cos(nerve), radius * math.sin(nerve))
    end = (start[0] + 0.8 * math.cos(nerve), start[1] + 0.8 * math.sin(nerve))
    axis.plot(*zip(start, end, strict=True), color=_NERVE, lw=9, solid_capstyle="butt", zorder=0)
    axis.text(end[0] + 0.12, end[1] - 0.05, "optic nerve", fontsize=10, color=_INK, va="center")
    axis.plot(center + radius, 0, marker="o", markersize=3, color=_RETINA)
    axis.text(center + radius + 0.15, 0, "fovea", fontsize=10, color=_INK, va="center")

    iris_x = EYE_LENS_X - 0.33
    rim = math.sqrt(outer**2 - (iris_x - center) ** 2)
    for sign in (1, -1):
        axis.plot(
            [iris_x, iris_x], [sign * 0.58, sign * rim], color=_IRIS, lw=3, solid_capstyle="butt"
        )
    axis.add_patch(
        Ellipse(
            (EYE_LENS_X + 0.07, 0), 0.5, 1.5, facecolor=_PALE, edgecolor=_EDGE, lw=1.2, zorder=2
        )
    )
    for ray in eye.rays:
        xs, ys = zip(*ray.points, strict=True)
        color = VAL_COLOR if ys[0] > 0 else TRAIN_COLOR
        axis.plot(xs, ys, color=color, lw=1.1, zorder=4)
        axis.plot(xs[0], ys[0], marker="o", markersize=4, color=color, zorder=4)

    labels = (
        ("cornea", (EYE_CORNEA_X + 0.26, 0.75), (4.7, 1.6)),
        ("iris", (iris_x, 0.95), (5.9, 1.95)),
        ("lens", (EYE_LENS_X + 0.07, -0.72), (7.35, -2.05)),
        ("retina", (center + radius * 0.5, radius * 0.866), (9.4, 2.0)),
    )
    for text, point, place in labels:
        axis.annotate(
            text,
            xy=point,
            xytext=place,
            fontsize=10,
            color=_INK,
            ha="center",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#8AA0B4", "lw": 0.8},
        )

    shown = 0.9
    callout = 10.8
    axis.imshow(
        picture.transpose(Image.Transpose.ROTATE_180),
        extent=(callout, callout + 2 * shown, -shown, shown),
        zorder=1,
    )
    for sign in (1, -1):
        axis.plot(
            [eye.image_x, callout],
            [sign * abs(eye.image_half), sign * shown],
            color="#8AA0B4",
            lw=0.8,
            linestyle="--",
        )
    middle = callout + shown
    axis.text(
        middle, shown + 0.2, "On the retina, enlarged", ha="center", fontsize=10.5, color=_INK
    )
    axis.text(
        middle,
        -shown - 0.15,
        "upside down, reversed\nleft to right",
        ha="center",
        va="top",
        fontsize=10.5,
        color=_INK,
    )
    return figure


def _photoreceptor(axis: plt.Axes, x: float, kind: str) -> None:
    """A rod (tall, gray) or a cone (short, tapered, colored by type)."""
    if kind == "rod":
        axis.add_patch(Rectangle((x - 0.07, 0.75), 0.14, 1.65, facecolor=_ROD, edgecolor="none"))
        return
    color = _CONES[kind]
    axis.add_patch(Rectangle((x - 0.1, 1.45), 0.2, 0.95, facecolor=color, edgecolor="none"))
    axis.add_patch(
        Polygon([(x - 0.1, 1.45), (x + 0.1, 1.45), (x, 0.85)], facecolor=color, edgecolor="none")
    )


def _wire(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    axis.plot(*zip(start, end, strict=True), color="#6B7C8F", lw=0.8, zorder=1)


def plot_retina() -> Figure:
    """The retina's layers in cross-section, at the fovea and farther out. A schematic."""
    figure, axis = _new(9.2, 6.5)
    axis.set_xlim(0.3, 13.4)
    axis.set_ylim(0.2, 7.75)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(
        "Schematic of the retina in cross-section. Simplified, not to scale.",
        fontsize=11.5,
        color=_INK,
    )
    photoreceptor_top, bipolar_y, ganglion_y = 2.4, 3.8, 5.4

    axis.text(10.6, 7.3, "Light enters from\nthis side", fontsize=10.5, color=_LIGHT, va="center")
    for x in (3.0, 3.45, 3.9, 5.7, 7.3, 9.3):
        axis.plot([x, x], [2.45, 7.2], color=_LIGHT, lw=1.0, alpha=0.5, linestyle="--", zorder=0)
        axis.annotate(
            "",
            xy=(x, 7.05),
            xytext=(x, 7.5),
            arrowprops={"arrowstyle": "->", "color": _LIGHT, "lw": 1.2},
        )
    axis.add_patch(Rectangle((0.4, 0.42), 9.8, 0.2, facecolor="#5B4A3F", edgecolor="none"))

    # Fovea: the inner layers are pushed aside, so light reaches the cones directly.
    fovea_cones = ((3.0, "L"), (3.45, "M"), (3.9, "L"))
    fovea_bipolars = (1.45, 1.9, 2.35)
    fovea_ganglions = (0.85, 1.35, 1.85)
    for (cone_x, kind), bipolar_x, ganglion_x in zip(
        fovea_cones, fovea_bipolars, fovea_ganglions, strict=True
    ):
        _photoreceptor(axis, cone_x, kind)
        _wire(axis, (cone_x, photoreceptor_top), (bipolar_x, bipolar_y - 0.25))
        _wire(axis, (bipolar_x, bipolar_y + 0.25), (ganglion_x, ganglion_y - 0.24))

    # Farther out: many photoreceptors pool into one ganglion cell. Rods and cones
    # are interleaved in a real retina; they are grouped here so the wires stay legible.
    xs = [5.3 + 0.4 * index for index in range(11)]
    cones = {8: "S", 9: "M", 10: "L"}
    rod_bipolar, cone_bipolar, amacrine, ganglion = 6.7, 8.9, (7.6, 4.6), 8.3
    for index, x in enumerate(xs):
        kind = cones.get(index, "rod")
        _photoreceptor(axis, x, kind)
        target = rod_bipolar if kind == "rod" else cone_bipolar
        _wire(axis, (x, photoreceptor_top), (target, bipolar_y - 0.25))
    _wire(axis, (rod_bipolar, bipolar_y + 0.25), amacrine)
    _wire(axis, amacrine, (ganglion, ganglion_y - 0.24))
    _wire(axis, (cone_bipolar, bipolar_y + 0.25), (ganglion, ganglion_y - 0.24))
    axis.add_patch(
        Polygon(
            [
                (amacrine[0] - 0.16, amacrine[1] - 0.12),
                (amacrine[0] + 0.16, amacrine[1] - 0.12),
                (amacrine[0], amacrine[1] + 0.16),
            ],
            facecolor=_PALE,
            edgecolor=_EDGE,
            lw=0.9,
            zorder=2,
        )
    )
    axis.text(
        amacrine[0] - 0.25,
        amacrine[1] + 0.25,
        "amacrine cell",
        fontsize=9.5,
        color=_INK,
        ha="right",
    )
    axis.add_patch(
        Ellipse((7.3, 2.75), 4.3, 0.17, facecolor="#D7DDE3", edgecolor=_EDGE, lw=0.6, zorder=0)
    )
    axis.text(9.6, 2.75, "horizontal cell", fontsize=9.5, color=_INK, va="center")

    for x in (*fovea_bipolars, rod_bipolar, cone_bipolar):
        axis.add_patch(
            Ellipse((x, bipolar_y), 0.26, 0.5, facecolor=_PALE, edgecolor=_EDGE, lw=0.9, zorder=2)
        )
    spikes = (
        (8.5, 8.9, 9.6),
        (8.4, 8.7, 9.1, 9.4, 9.8, 10.05),
        (8.8, 9.5),
        (8.45, 8.75, 9.2, 9.55, 9.9),
    )
    for level, (x, ticks) in enumerate(zip((*fovea_ganglions, ganglion), spikes, strict=True)):
        axis.add_patch(
            Circle((x, ganglion_y), 0.24, facecolor=TRAIN_COLOR, edgecolor="none", zorder=2)
        )
        axon_y = 6.0 + 0.22 * level
        axis.plot(
            [x, x, 10.2], [ganglion_y + 0.24, axon_y, axon_y], color=TRAIN_COLOR, lw=1.0, zorder=1
        )
        for tick in ticks:
            axis.plot([tick, tick], [axon_y - 0.08, axon_y + 0.08], color=_INK, lw=1.0)
    axis.annotate(
        "",
        xy=(10.5, 6.33),
        xytext=(10.2, 6.33),
        arrowprops={"arrowstyle": "->", "color": TRAIN_COLOR, "lw": 1.2},
    )
    axis.text(10.6, 6.33, "pulses, to the\noptic nerve", fontsize=10, color=_INK, va="center")

    axis.text(2.4, 6.95, "Fovea", fontsize=10.5, color=_INK, ha="center")
    axis.text(7.5, 6.95, "Farther out", fontsize=10.5, color=_INK, ha="center")
    rows = (
        (ganglion_y, "Ganglion cells", "the retina's output"),
        (bipolar_y, "Bipolar cells", "smooth voltage changes"),
        (1.6, "Photoreceptors", "smooth voltage changes"),
        (0.52, "Back of the eye", ""),
    )
    for y, name, note in rows:
        axis.text(10.6, y + (0.17 if note else 0), name, fontsize=10.5, color=_INK, va="center")
        if note:
            axis.text(
                10.6, y - 0.24, note, fontsize=9.5, color="#5C6B7A", va="center", style="italic"
            )
    return figure


def plot_channel_planes(image: Image.Image) -> Figure:
    """Red, green, and blue planes of one RGB image, values 0–255."""
    rgb = image.convert("RGB")
    channels = rgb.split()
    figure, axes = plt.subplots(1, 3, figsize=(9.2, 3.3), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    titles = ("Red", "Green", "Blue")
    cmaps = ("Reds", "Greens", "Blues")
    for axis, channel, title, cmap in zip(axes, channels, titles, cmaps, strict=True):
        shown = axis.imshow(channel, cmap=cmap, vmin=0, vmax=255)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)
    return figure


def plot_number_grid(crop: Sequence[Sequence[tuple[int, int, int]]]) -> Figure:
    """Red-channel integers for a small crop, drawn in the cells."""
    if not crop or not crop[0]:
        raise ValueError("crop is empty.")
    rows = len(crop)
    cols = len(crop[0])
    red = [[pixel[0] for pixel in row] for row in crop]
    figure, axis = _new(5.2, 4.6)
    image = axis.imshow(red, cmap="Reds", vmin=0, vmax=255)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    for row in range(rows):
        for col in range(cols):
            value = red[row][col]
            ink = "white" if value > 160 else _INK
            axis.text(col, row, str(value), ha="center", va="center", color=ink, fontsize=8)
    axis.set_xticks(range(cols))
    axis.set_yticks(range(rows))
    axis.set_title("Red channel, 0–255")
    axis.tick_params(labelsize=8)
    return figure


def plot_normalization(
    raw: tuple[int, int, int],
    unit: Sequence[float],
    normalized: Sequence[float],
) -> tuple[Figure, Figure]:
    """Two charts: 0–1 scaling, then ImageNet normalization, for one pixel."""
    names = ["Red", "Green", "Blue"]
    colors = ["#B23A48", "#2E7D4F", _EDGE]
    scaled, axis = _panel()
    axis.bar(names, list(unit), color=colors)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Value")
    axis.set_title(f"Divide by 255  ·  pixel ({raw[0]}, {raw[1]}, {raw[2]})")
    shifted, other = _panel()
    _quiet(other)
    other.axhline(0, color="#8AA0B4", linewidth=0.8)
    other.bar(names, list(normalized), color=colors)
    other.set_ylabel("Normalized value")
    other.set_title("Subtract the ImageNet mean, divide by its standard deviation")
    return scaled, shifted


def plot_batch_layout(image_size: int, channels: int = 3) -> Figure:
    """One image as stacked channels, and the batch shape this app actually uses."""
    figure, axis = _new(9.2, 3.6)
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 6)
    axis.axis("off")
    swatches = ("#C46B2C", "#2E7D4F", _EDGE)
    names = ("Red", "Green", "Blue")
    for index in range(channels):
        origin = 0.6 + index * 0.38
        axis.add_patch(
            FancyBboxPatch(
                (origin, 0.9 + index * 0.28),
                3.1,
                3.3,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor=swatches[index],
                edgecolor="white",
                linewidth=1.5,
                alpha=0.92,
            )
        )
        axis.text(
            origin + 1.55,
            2.5 + index * 0.28,
            names[index],
            ha="center",
            va="center",
            color="white",
            fontsize=11,
        )
    axis.text(
        6.3,
        4.5,
        "What the eye sees",
        color=_INK,
        fontsize=11,
    )
    axis.text(
        6.3,
        3.7,
        f"height × width × {channels} colors",
        color=_INK,
        fontsize=11,
    )
    axis.text(6.3, 2.3, "What this app feeds the network", color=_INK, fontsize=11)
    axis.text(
        6.3,
        1.5,
        f"one image:  {channels} × {image_size} × {image_size}",
        color=_INK,
        fontsize=11,
    )
    axis.text(
        6.3,
        0.7,
        f"a batch:  N × {channels} × {image_size} × {image_size}",
        color=_INK,
        fontsize=11,
    )
    return figure


def plot_neuron(
    inputs: Sequence[float],
    weights: Sequence[float],
    bias: float,
) -> Figure:
    """Each input's contribution, and the total after the bias."""
    parts, total = neuron(inputs, weights, bias)
    figure, axis = _panel()
    labels = [f"x{index + 1}·w{index + 1}" for index in range(len(parts))] + ["bias", "output"]
    values = [*parts, bias, total]
    colors = [TRAIN_COLOR] * len(parts) + [QUIET_COLOR, VAL_COLOR]
    axis.bar(labels, values, color=colors)
    axis.axhline(0, color="#8AA0B4", linewidth=0.8)
    axis.set_ylabel("Contribution")
    axis.set_title(f"Weighted sum + bias  =  {total:.2f}")
    return figure


def plot_softmax(scores: Sequence[float]) -> Figure:
    """Raw scores beside the shares they become."""
    shares = softmax(scores)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    labels = [f"Class {index + 1}" for index in range(len(scores))]
    for axis in axes:
        _quiet(axis)
    axes[0].bar(labels, list(scores), color=QUIET_COLOR)
    axes[0].axhline(0, color="#8AA0B4", linewidth=0.8)
    axes[0].set_title("Scores (can be negative)")
    axes[0].set_ylabel("Score")
    winner = max(range(len(shares)), key=lambda index: shares[index])
    colors = [TRAIN_COLOR if index == winner else QUIET_COLOR for index in range(len(shares))]
    axes[1].bar(labels, [share * 100 for share in shares], color=colors)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Softmax shares (add to 100%)")
    axes[1].set_ylabel("Share (%)")
    return figure


def plot_cross_entropy() -> Figure:
    """Negative log of the correct class's share, for a single image."""
    shares = [index / 200 for index in range(2, 201)]
    losses = [cross_entropy(share) for share in shares]
    figure, axis = _panel()
    axis.plot(shares, losses, color=TRAIN_COLOR, linewidth=2)
    for mark in (0.1, 0.5, 0.9):
        axis.scatter([mark], [cross_entropy(mark)], color=VAL_COLOR, zorder=3)
        axis.annotate(
            f"p={mark:.1f}\nloss={cross_entropy(mark):.2f}",
            (mark, cross_entropy(mark)),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=8,
            color=_INK,
        )
    axis.set_xlim(0, 1)
    axis.set_xlabel("Share given to the correct class")
    axis.set_ylabel("Loss  −log(share)")
    axis.set_title("One image. A sure miss costs more than a near miss.")
    return figure


def plot_descent(learning_rate: float, steps: int = 8) -> Figure:
    """Plain gradient descent on (w − 2)². Not Adam, and not the ResNet."""
    path = descent_path(-1.0, learning_rate, steps)
    grid = [index / 20 for index in range(-20, 121)]
    figure, axis = _panel()
    axis.plot(grid, [toy_loss(point) for point in grid], color=QUIET_COLOR, linewidth=2)
    axis.plot(path, [toy_loss(point) for point in path], color=TRAIN_COLOR, marker="o")
    axis.scatter([path[0]], [toy_loss(path[0])], color=VAL_COLOR, zorder=3)
    axis.set_xlabel("The one weight")
    axis.set_ylabel("Toy loss")
    axis.set_title(
        f"Step size {learning_rate:.2f} on (weight − 2)². A sketch of step size, not Adam."
    )
    return figure


def plot_convolution(
    image: Sequence[Sequence[float]],
    top: int,
    left: int,
    kernel: Sequence[Sequence[float]] = VERTICAL_EDGE,
) -> Figure:
    """A hand-built filter on a real luminance grid, and the window it is on."""
    response = convolve_valid(image, kernel)
    height = len(kernel)
    width = len(kernel[0])
    figure, axes = plt.subplots(1, 3, figsize=(9.4, 3.5), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].add_patch(
        Rectangle(
            (left - 0.5, top - 0.5),
            width,
            height,
            fill=False,
            edgecolor="#C46B2C",
            linewidth=1.5,
        )
    )
    axes[0].set_title("Luminance")
    axes[1].imshow(response, cmap="coolwarm")
    axes[1].scatter([left], [top], s=30, color=_INK)
    axes[1].set_title("Filter response")
    patch = [[image[top + row][left + col] for col in range(width)] for row in range(height)]
    text = "Window\n" + "\n".join("  ".join(f"{value:5.0f}" for value in row) for row in patch)
    text += "\n\nFilter\n" + "\n".join(
        "  ".join(f"{value:5.0f}" for value in row) for row in kernel
    )
    dot = convolve_at(image, kernel, top, left)
    text += f"\n\nDot product\n{dot:.0f}"
    axes[2].axis("off")
    axes[2].text(0.0, 0.95, text, va="top", family="monospace", fontsize=9, color=_INK)
    for axis in axes[:2]:
        axis.set_xticks([])
        axis.set_yticks([])
    return figure


def plot_residual() -> Figure:
    """A residual block: two convolutions, then add the input back."""
    figure, axis = _new(9.2, 4.2)
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 7)
    axis.axis("off")
    boxes = (
        (0.5, 2.6, "Input"),
        (3.0, 2.6, "3×3 conv\nbatch norm\nReLU"),
        (5.7, 2.6, "3×3 conv\nbatch norm"),
        (8.4, 2.6, "Add"),
        (10.4, 2.6, "ReLU"),
    )
    for x, y, label in boxes:
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                1.8,
                1.7,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=_PALE,
                edgecolor=_EDGE,
                linewidth=1.2,
            )
        )
        axis.text(x + 0.9, y + 0.85, label, ha="center", va="center", fontsize=8, color=_INK)
    for start, end in ((2.3, 3.0), (4.8, 5.7), (7.5, 8.4), (10.2, 10.4)):
        axis.annotate(
            "",
            xy=(end, 3.45),
            xytext=(start, 3.45),
            arrowprops={"arrowstyle": "->", "color": _EDGE, "lw": 1.2},
        )
    axis.annotate(
        "",
        xy=(8.7, 4.3),
        xytext=(1.4, 4.3),
        arrowprops={
            "arrowstyle": "->",
            "color": VAL_COLOR,
            "lw": 1.4,
            "connectionstyle": "arc3,rad=-0.35",
        },
    )
    axis.text(
        4.6,
        6.15,
        "Add the input. If the shape changed, a 1×1 convolution reshapes it first.",
        ha="center",
        color=VAL_COLOR,
        fontsize=9,
    )
    axis.text(
        6.0,
        0.8,
        "The block learns a change to the features. The added path still carries the input.",
        ha="center",
        color=_INK,
        fontsize=9,
    )
    return figure


def plot_epoch_strip(images: int, batch_size: int, *, drop_last: bool) -> Figure:
    """One epoch as groups of images, using the counts the caller computed."""
    if images < 1 or batch_size < 1:
        raise ValueError("images and batch_size must be positive.")
    figure, axis = _new(9.2, 2.6)
    axis.set_xlim(-0.2, images + 0.4)
    axis.set_ylim(0, 3)
    axis.axis("off")
    kept = images - 1 if drop_last and images % batch_size == 1 else images
    for index in range(images):
        dropped = index >= kept
        group = index // batch_size
        color = "#D7DDE3" if dropped else (TRAIN_COLOR if group % 2 == 0 else "#4E86B8")
        axis.add_patch(Rectangle((index * 1.0, 1.1), 0.82, 0.9, facecolor=color, edgecolor="white"))
    axis.text(
        0,
        2.4,
        f"{images} training images  ·  batch size {batch_size}",
        color=_INK,
        fontsize=11,
    )
    note = (
        "One image set aside so a batch is never a single image."
        if drop_last
        else ("Each shaded group is one weight update.")
    )
    axis.text(0, 0.35, note, color=_INK, fontsize=9)
    return figure


def plot_overfit_sketch() -> Figure:
    """The shape to look for. The numbers are not from a run."""
    epochs = list(range(1, 9))
    train = [1.0, 0.72, 0.5, 0.34, 0.24, 0.16, 0.11, 0.07]
    validation = [1.05, 0.84, 0.66, 0.58, 0.6, 0.72, 0.88, 1.02]
    figure, axis = _panel()
    axis.plot(epochs, train, color=TRAIN_COLOR, marker="o", label="Train")
    axis.plot(epochs, validation, color=VAL_COLOR, marker="o", label="Validation")
    axis.set_xlabel("Epoch")
    axis.set_yticks([])
    axis.set_ylabel("Loss")
    axis.set_title("Sketch of overfitting. Not a measurement.")
    axis.legend(frameon=False)
    return figure


def plot_bars(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    xlabel: str,
    title: str,
    color: str = TRAIN_COLOR,
) -> Figure:
    """Horizontal bars. ``labels`` and ``values`` must be the same length."""
    if len(labels) != len(values) or not labels:
        raise ValueError("labels and values must be the same non-empty length.")
    height = max(2.8, 0.42 * len(labels) + 1.2)
    figure, axis = plt.subplots(figsize=(9.2, height), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    _quiet(axis)
    positions = list(range(len(labels)))
    axis.barh(positions, list(values), color=color)
    axis.set_yticks(positions, labels=list(labels))
    axis.invert_yaxis()
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    axis.grid(True, axis="x", color="#E1E4E8", linewidth=0.8)
    axis.grid(False, axis="y")
    return figure


def plot_memory_parts(
    labels: Sequence[str],
    values: Sequence[int],
    *,
    parts_list: Sequence[bool],
) -> Figure:
    """Byte counts. Entries marked as a parts list are drawn in the other color."""
    if not (len(labels) == len(values) == len(parts_list)) or not labels:
        raise ValueError("labels, values, and parts_list must match and be non-empty.")
    colors = [VAL_COLOR if flag else TRAIN_COLOR for flag in parts_list]
    height = max(2.8, 0.46 * len(labels) + 1.3)
    figure, axis = plt.subplots(figsize=(9.2, height), dpi=120, constrained_layout=True)
    figure.patch.set_facecolor("white")
    _quiet(axis)
    positions = list(range(len(labels)))
    axis.barh(positions, [value / (1024**2) for value in values], color=colors)
    axis.set_yticks(positions, labels=list(labels))
    axis.invert_yaxis()
    axis.set_xlabel("MiB")
    axis.set_title("Memory parts for this model and this batch")
    axis.grid(True, axis="x", color="#E1E4E8", linewidth=0.8)
    axis.grid(False, axis="y")
    return figure


def varying_indexes(maps: torch.Tensor, count: int) -> torch.Tensor:
    """Indexes of the ``count`` slices with the largest spatial variance.

    ``maps`` is (count_all, height, width) or (count_all, channels, height, width).
    Variance is over every axis except the first.
    """
    if maps.ndim < 2:
        raise ValueError("maps needs a slice axis and a spatial axis.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer.")
    kept = min(count, int(maps.shape[0]))
    flat = maps.detach().float().reshape(maps.shape[0], -1)
    score = flat.var(dim=1)
    return torch.topk(score, k=kept).indices


def display_filters(weight: torch.Tensor, count: int = 8) -> torch.Tensor:
    """``count`` filters scaled independently to 0–1, shape (count, 3, k, k).

    The scaling is for the picture only. It is not a normalization the network uses.
    """
    if weight.ndim != 4 or int(weight.shape[1]) != 3:
        raise ValueError("expected conv weights of shape (filters, 3, k, k).")
    indexes = varying_indexes(weight, count)
    chosen = weight.detach().float().cpu()[indexes]
    tiles: list[torch.Tensor] = []
    for tile in chosen:
        low = float(tile.min())
        high = float(tile.max())
        if high - low < 1e-8:
            tiles.append(torch.zeros_like(tile))
        else:
            tiles.append((tile - low) / (high - low))
    return torch.stack(tiles)


def plot_filter_tiles(tiles: torch.Tensor) -> Figure:
    """RGB filter tiles. ``tiles`` is (n, 3, k, k) in 0–1."""
    if tiles.ndim != 4 or int(tiles.shape[1]) != 3:
        raise ValueError("tiles must have shape (n, 3, k, k).")
    count = int(tiles.shape[0])
    columns = min(8, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(9.2, 1.6 * rows + 0.4),
        dpi=120,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("white")
    flat = list(axes.flat) if count > 1 else [axes]
    for axis, tile in zip(flat, tiles, strict=False):
        picture = tile.permute(1, 2, 0).numpy()
        axis.imshow(picture, interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in flat[count:]:
        axis.axis("off")
    return figure


@functools.lru_cache(maxsize=1)
def novel_conv1_weight() -> torch.Tensor:
    """First-layer filters from a seeded From Scratch ResNet, before any training.

    The global RNG is restored. The tensor is cached and must not be modified.
    """
    state = torch.get_rng_state()
    try:
        torch.manual_seed(0)
        model = create_model(2, LearningMode.NOVEL, weights=None)
        return model.conv1.weight.detach().cpu().clone()
    finally:
        torch.set_rng_state(state)


def conv1_feature_maps(weight: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Feature maps from a 7×7 stride-2 convolution using ``weight``.

    ``weight`` is (filters, 3, kernel, kernel). ``batch`` is NCHW. The model's
    own module is not moved; a temporary convolution runs on CPU.
    """
    if weight.ndim != 4:
        raise ValueError("weight must be (filters, channels, kernel, kernel).")
    if batch.ndim != 4:
        raise ValueError("batch must be NCHW.")
    filters, channels, kernel, _width = (int(value) for value in weight.shape)
    # Building the temporary layer draws random weights. Restore the RNG so a
    # lesson cannot change the run the learner is about to start.
    state = torch.get_rng_state()
    try:
        layer = nn.Conv2d(
            channels,
            filters,
            kernel_size=kernel,
            stride=2,
            padding=kernel // 2,
            bias=False,
        )
        source = weight.detach().float().cpu()
        image = batch.detach().float().cpu()
        with torch.no_grad():
            layer.weight.copy_(source)
            maps = layer(image)
        return maps[0].clone()
    finally:
        torch.set_rng_state(state)


def plot_feature_maps(maps: torch.Tensor) -> Figure:
    """Grayscale feature maps, each scaled on its own. ``maps`` is (n, h, w)."""
    if maps.ndim != 3:
        raise ValueError("maps must have shape (n, h, w).")
    count = int(maps.shape[0])
    columns = min(8, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(9.2, 1.7 * rows + 0.3),
        dpi=120,
        constrained_layout=True,
    )
    figure.patch.set_facecolor("white")
    flat = list(axes.flat) if count > 1 else [axes]
    chosen = maps.detach().float().cpu()
    for axis, feature in zip(flat, chosen, strict=False):
        axis.imshow(feature.numpy(), cmap="magma")
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in flat[count:]:
        axis.axis("off")
    return figure
