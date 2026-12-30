"""A friendly node diagram of the ResNet-18 that the lab trains and tests.

The drawing matches the approved "B2 with stage panels" mockup: a generic input
picture, a first-look column, four stages of two residual blocks with one
shortcut arc per block, a summary node, and one labeled output node per class.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Literal

WIDTH = 1240
HEIGHT = 464
_TOP, _BOT = 86.0, 316.0
_LABEL_Y, _SUB_Y = 374.0, 401.0
_MID = (_TOP + _BOT) / 2
_RADIUS = 20.0
_IMAGE_X, _STEM_X = 73.0, 231.0
_POOL_X, _OUT_X = 1023.0, 1119.0
_BLOCKS = tuple((319.0 + 176 * i, 407.0 + 176 * i) for i in range(4))
_STAGE_SUBTITLES = ("patterns", "textures", "object parts", "full objects")

_INK = "#17202A"
_BLUE = "#1F4E79"
_PALE = "#E7EEF5"
_ORANGE = "#C46B2C"
_GOLD = "#F6BD4D"
_PEACH = "#FBE3D2"
_MUTED = "#5B6B7B"
_LEARN = "#B85A1E"
_GRAY_NODE = "#F2F3F4"
_GRAY_EDGE = "#AEB6BF"
_GRAY_LINK = "#DFE3E7"
_GRAY_ARC = "#B5AEAA"
_NEUTRAL_NODE = "#DCE5EF"
_NEUTRAL_EDGE = "#718AA3"
_NEUTRAL_LINK = "#C3CFDB"
_NEUTRAL_ARC = "#8CA0B3"
_NEUTRAL_FRAME = "#526F8B"
_FONT = "font-family:Source Sans Pro, Source Sans, Segoe UI, Helvetica, Arial, sans-serif"

#: "training" highlights what learns during training; "neutral" shows no learning-mode highlighting.
HighlightMode = Literal["training", "neutral"]

#: Input column labels, keyed by the image option the network is trained on.
INPUT_LABELS = {"fruits": "Simple image", "scenes": "Complex image", "upload": "Your image"}

#: Uploads allow up to eight classes, so every class gets its own output node.
#: More than this (not reachable in the app) are drawn as the first few and a "+k more" node.
MAX_OUTPUT_NODES = 8
#: Seven or eight outputs need a taller stack, and eight use slightly smaller nodes.
_MANY_OUTPUTS = 6
_SMALL_OUTPUT_RADIUS = 16.0
#: Longer class names are cut with an ellipsis; the full name stays in a tooltip.
MAX_LABEL_CHARS = 12


def _ys(count: int, top: float, bottom: float) -> list[float]:
    if count <= 1:
        return [_MID]
    step = (bottom - top) / (count - 1)
    return [top + index * step for index in range(count)]


def _text(
    x: float,
    y: float,
    value: str,
    size: float,
    weight: int = 400,
    fill: str = _INK,
    anchor: str = "middle",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{html.escape(value)}</text>'
    )


def _node(x: float, y: float, fill: str, stroke: str, radius: float = _RADIUS) -> str:
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.0f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="3.25"/>'
    )


def _mesh(
    x1: float, ys1: Sequence[float], x2: float, ys2: Sequence[float], color: str, width: float
) -> list[str]:
    return [
        f'<line x1="{x1 + _RADIUS:.1f}" y1="{a:.1f}" x2="{x2 - _RADIUS:.1f}" y2="{b:.1f}" '
        f'stroke="{color}" stroke-width="{width}"/>'
        for a in ys1
        for b in ys2
    ]


def _input_icon(x: float, cy: float, size: float = 96, frame: str = _BLUE) -> str:
    """A generic framed picture: mountains and a sun."""
    w = h = size
    return (
        f'<rect x="{x - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.0f}" height="{h:.0f}" rx="12" '
        f'fill="#FFFFFF" stroke="{frame}" stroke-width="2.6"/>'
        f'<circle cx="{x + w * 0.22:.1f}" cy="{cy - h * 0.2:.1f}" '
        f'r="{h * 0.11:.1f}" fill="{_GOLD}"/>'
        f'<path d="M {x - w * 0.43:.1f} {cy + h * 0.4:.1f} '
        f"L {x - w * 0.13:.1f} {cy - h * 0.04:.1f} "
        f"L {x + w * 0.07:.1f} {cy + h * 0.19:.1f} L {x + w * 0.23:.1f} {cy + h * 0.02:.1f} "
        f'L {x + w * 0.43:.1f} {cy + h * 0.4:.1f} Z" fill="{_PALE}" stroke="{_BLUE}" '
        f'stroke-width="2" stroke-linejoin="round"/>'
    )


def shorten(name: str, limit: int = MAX_LABEL_CHARS) -> str:
    """Trim a class name to limit characters, ending with an ellipsis when cut."""
    name = " ".join(str(name).split())
    if len(name) <= limit:
        return name
    return name[: limit - 1].rstrip() + "\u2026"


def output_slots(class_names: Sequence[str]) -> list[str | None]:
    """Output labels to draw; None marks the "+k more" node for hidden classes."""
    names = [str(name) for name in class_names]
    if len(names) <= MAX_OUTPUT_NODES:
        return list(names)
    return [*names[: MAX_OUTPUT_NODES - 1], None]


def _panels(scratch: bool) -> str:
    if scratch:
        style = (
            f'fill="{_LEARN}" fill-opacity="0.055" stroke="{_LEARN}" '
            'stroke-opacity="0.18" stroke-width="1"'
        )
    else:
        style = 'fill="#EDF1F5" fill-opacity="0.9" stroke="#DCE3EA" stroke-width="1"'
    rects = "".join(
        f'<rect x="{first - 34:.1f}" y="52" width="{second - first + 68:.1f}" height="298" '
        f'rx="20" {style}/>'
        for first, second in _BLOCKS
    )
    return f'<g class="ic-stage-panels">{rects}</g>'


def network_diagram_svg(
    class_names: Sequence[str],
    *,
    scratch: bool = False,
    input_label: str = "Your image",
    key: str = "network",
    highlight: HighlightMode = "training",
) -> str:
    """Inline SVG of ResNet-18 with one output node per class, scaled to its container.

    With scratch, the whole network is highlighted as learning (From Scratch);
    otherwise only the final connections from Summary to Answer are highlighted (Pretrained).
    With highlight="neutral", the whole network is drawn in gray-blue, whatever scratch is.
    """
    neutral = highlight == "neutral"
    if neutral:
        scratch = False
    names = [str(name) for name in class_names]
    count = len(names)
    marker = "ic-net-arrow-" + html.escape(key, quote=True)

    link_color = _LEARN if scratch else _GRAY_LINK
    link_width = 1.6 if scratch else 1.4
    node_fill = _PEACH if scratch else _GRAY_NODE
    node_edge = _LEARN if scratch else _GRAY_EDGE
    arc_color = _LEARN if scratch else _GRAY_ARC
    final_link, final_width = _LEARN, 3.6
    out_fill, out_edge = _PEACH, _ORANGE
    if neutral:
        link_color, link_width = _NEUTRAL_LINK, 1.5
        node_fill = out_fill = _NEUTRAL_NODE
        node_edge = out_edge = _NEUTRAL_EDGE
        arc_color = _NEUTRAL_ARC
        final_link, final_width = link_color, link_width

    columns = [column for pair in _BLOCKS for column in pair]
    stage_ys = _ys(4, _TOP, _BOT)
    stem_ys = _ys(3, _TOP + 16, _BOT - 16)

    links: list[str] = []
    for y in stem_ys:
        links.append(
            f'<line x1="{_IMAGE_X + 48:.0f}" y1="201" x2="{_STEM_X - _RADIUS:.0f}" y2="{y:.1f}" '
            f'stroke="{link_color}" stroke-width="{link_width}"/>'
        )
    previous_x, previous_ys = _STEM_X, stem_ys
    for column in columns:
        links += _mesh(previous_x, previous_ys, column, stage_ys, link_color, link_width)
        previous_x, previous_ys = column, stage_ys
    links += _mesh(previous_x, previous_ys, _POOL_X, [_MID], link_color, link_width)

    slots = output_slots(names)
    if len(slots) > 7:
        out_top, out_bot = 42.0, 338.0
    elif len(slots) > _MANY_OUTPUTS:
        out_top, out_bot = 46.0, 332.0
    elif len(slots) > 4:
        out_top, out_bot = 70.0, 320.0
    else:
        out_top, out_bot = _TOP + 8, _BOT - 8
    out_radius = _SMALL_OUTPUT_RADIUS if len(slots) > 7 else _RADIUS
    out_ys = _ys(len(slots), out_top, out_bot) if slots else []
    for y in out_ys:
        distance = ((_OUT_X - _POOL_X) ** 2 + (y - _MID) ** 2) ** 0.5
        ux, uy = (_OUT_X - _POOL_X) / distance, (y - _MID) / distance
        links.append(
            f'<line x1="{_POOL_X + ux * _RADIUS:.1f}" y1="{_MID + uy * _RADIUS:.1f}" '
            f'x2="{_OUT_X - ux * out_radius:.1f}" y2="{y - uy * out_radius:.1f}" '
            f'stroke="{final_link}" stroke-width="{final_width}"/>'
        )

    parts: list[str] = [_panels(scratch)]
    parts.append(
        f'<defs><marker id="{marker}" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{arc_color}"/></marker></defs>'
    )
    parts.append("<g>" + "".join(links) + "</g>")
    parts.append(_input_icon(_IMAGE_X, 201, frame=_NEUTRAL_FRAME if neutral else _BLUE))
    parts.append(_text(_IMAGE_X, _LABEL_Y, input_label, 17, 600))
    for y in stem_ys:
        parts.append(_node(_STEM_X, y, node_fill, node_edge))
    for column in columns:
        for y in stage_ys:
            parts.append(_node(column, y, node_fill, node_edge))

    arc_top = _TOP - _RADIUS + 2
    for index, (start_x, end_x) in enumerate(zip([_STEM_X, *columns[:-1]], columns, strict=True)):
        start_y = (stem_ys[0] - _RADIUS + 2) if index == 0 else arc_top
        parts.append(
            f'<path d="M {start_x:.1f} {start_y:.1f} C {start_x:.1f} {arc_top - 46:.1f}, '
            f'{end_x:.1f} {arc_top - 46:.1f}, {end_x:.1f} {arc_top - 3:.1f}" fill="none" '
            f'stroke="{arc_color}" stroke-width="2.4" marker-end="url(#{marker})"/>'
        )

    title_fill = _INK if scratch or neutral else "#4F5963"
    sub_fill = _MUTED if scratch or neutral else "#687381"

    def caption(cx: float, title: str, subtitle: str, final: bool = False) -> None:
        parts.append(_text(cx, _LABEL_Y, title, 17, 600, _INK if final else title_fill))
        if subtitle:
            parts.append(_text(cx, _SUB_Y, subtitle, 14.5, 400, _MUTED if final else sub_fill))

    caption(_STEM_X, "First look", "edges/colors")
    for (first, second), index in zip(_BLOCKS, range(4), strict=True):
        caption((first + second) / 2, f"Stage {index + 1}", _STAGE_SUBTITLES[index])
    parts.append(_node(_POOL_X, _MID, node_fill, node_edge))
    caption(_POOL_X, "Summary", "all features")

    label_x = _OUT_X + out_radius + 10
    for slot, y in zip(slots, out_ys, strict=True):
        parts.append(_node(_OUT_X, y, out_fill, out_edge, out_radius))
        if slot is None:
            hidden = count - (MAX_OUTPUT_NODES - 1)
            parts.append(_text(label_x, y + 5.5, f"+{hidden} more", 16, 400, _MUTED, "start"))
            continue
        shown = shorten(slot)
        label = _text(label_x, y + 5.5, shown, 16, 400, _INK, "start")
        if shown != " ".join(slot.split()):
            label = label.replace(">", f"><title>{html.escape(slot)}</title>", 1)
        parts.append(label)
    if not slots:
        parts.append(_text(_OUT_X, _MID + 5.5, "add classes", 15, 400, _MUTED))
    plural = "class" if count == 1 else "classes"
    caption(_OUT_X + 28, "Answer", f"{count} {plural}", final=True)

    # Mode annotation above the diagram.
    if not neutral:
        by = 16
        if scratch:
            left, right = _STEM_X - _RADIUS, _OUT_X + _RADIUS
            note = "From Scratch: the whole network learns"
            color = _LEARN
        else:
            left, right = _STEM_X - _RADIUS, _POOL_X + _RADIUS
            note = "Pretrained: already trained, stays fixed"
            color = "#8A949E"
        center = (left + right) / 2
        half = len(note) * 3.55 + 14
        parts.append(
            f'<path d="M {left:.1f} {by + 8} V {by} H {center - half:.1f} '
            f'M {center + half:.1f} {by} H {right:.1f} V {by + 8}" fill="none" '
            f'stroke="{color}" stroke-width="1.2"/>'
        )
        parts.append(
            _text(
                center, by + 4.5, note, 14, 600 if scratch else 400, _LEARN if scratch else _MUTED
            )
        )
        if not scratch:
            start, end = _POOL_X + 40, _OUT_X + 80
            middle = (start + end) / 2
            parts.append(
                f'<path d="M {start:.1f} {by + 8} V {by} H {middle - 47:.1f} '
                f'M {middle + 47:.1f} {by} H {end:.1f} V {by + 8}" fill="none" '
                f'stroke="{_LEARN}" stroke-width="1.2"/>'
            )
            parts.append(_text(middle, by + 4.5, "learns now", 14, 600, _LEARN))
    # Legend across the width.
    ly = 448
    parts.append(
        f'<line x1="30" y1="{ly - 26}" x2="{WIDTH - 30}" y2="{ly - 26}" '
        'stroke="#ECEEEF" stroke-width="1"/>'
    )
    parts.append(
        f'<path d="M 34 {ly + 2} C 34 {ly - 14}, 74 {ly - 14}, 74 {ly}" fill="none" '
        f'stroke="{arc_color}" stroke-width="2.4" marker-end="url(#{marker})"/>'
    )
    parts.append(
        _text(
            86,
            ly,
            "shortcut: each block also passes its input straight ahead",
            14,
            400,
            _MUTED,
            "start",
        )
    )
    if not neutral:
        parts.append(
            f'<line x1="560" y1="{ly - 4}" x2="592" y2="{ly - 4}" '
            f'stroke="{_LEARN}" stroke-width="3.6"/>'
        )
        parts.append(
            _text(604, ly, "highlighted = learns during training", 14, 400, _MUTED, "start")
        )
        if not scratch:
            parts.append(
                f'<line x1="1000" y1="{ly - 4}" x2="1032" y2="{ly - 4}" '
                f'stroke="{_GRAY_EDGE}" stroke-width="2"/>'
            )
            parts.append(_text(1044, ly, "gray = already trained", 14, 400, _MUTED, "start"))
    mode = "From Scratch" if scratch else "Pretrained"
    network = "for testing" if neutral else f"({mode})"
    classes = ", ".join(name for name in names if name)
    description = (
        f"Diagram of the ResNet-18 network {network}: an image passes through a first look, "
        "four stages of two blocks with shortcut connections, and a summary, and ends in "
        f"{count} output {plural}" + (f": {classes}." if classes else ".")
    )
    return (
        f'<div class="ic-network-diagram" data-diagram="{html.escape(key, quote=True)}">'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="100%" role="img" aria-label="{html.escape(description, quote=True)}" '
        f'style="display:block;height:auto;{_FONT}">'
        f"<title>{html.escape(description)}</title>" + "".join(parts) + "</svg></div>"
    )
