"""The ResNet-18 node diagram drawn on the Training and Testing cards."""

from __future__ import annotations

from xml.etree import ElementTree

from app.network_diagram import INPUT_LABELS, network_diagram_svg, output_slots, shorten

SVG = "{http://www.w3.org/2000/svg}"
FRUITS = ("apple", "orange", "banana")


def parse(svg: str) -> ElementTree.Element:
    return ElementTree.fromstring(svg[svg.index("<svg") : svg.index("</svg>") + 6])


def texts(root: ElementTree.Element) -> list[str]:
    return ["".join(element.itertext()) for element in root.iter(f"{SVG}text")]


def output_nodes(root: ElementTree.Element) -> list[ElementTree.Element]:
    return [circle for circle in root.iter(f"{SVG}circle") if circle.get("cx") == "1119.0"]


def test_resnet_columns_have_the_expected_node_counts() -> None:
    root = parse(network_diagram_svg(FRUITS))
    columns: dict[str, int] = {}
    for circle in root.iter(f"{SVG}circle"):
        if circle.get("r") == "20":
            columns[circle.get("cx", "")] = columns.get(circle.get("cx", ""), 0) + 1
    assert columns["231.0"] == 3  # First look
    for x in ("319.0", "407.0", "495.0", "583.0", "671.0", "759.0", "847.0", "935.0"):
        assert columns[x] == 4  # two block columns in each of four stages
    assert columns["1023.0"] == 1  # Summary
    assert columns["1119.0"] == 3  # Answer
    arcs = [path for path in root.iter(f"{SVG}path") if path.get("marker-end")]
    assert len(arcs) == 9  # one shortcut per block, plus the legend sample


def test_stage_panels_sit_behind_each_stage() -> None:
    root = parse(network_diagram_svg(FRUITS))
    panels = root.find(f"{SVG}g[@class='ic-stage-panels']")
    assert panels is not None
    rects = list(panels)
    assert [rect.get("x") for rect in rects] == ["285.0", "461.0", "637.0", "813.0"]
    assert {rect.get("fill") for rect in rects} == {"#EDF1F5"}
    scratch = parse(network_diagram_svg(FRUITS, scratch=True))
    scratch_panels = scratch.find(f"{SVG}g[@class='ic-stage-panels']")
    assert scratch_panels is not None
    assert {rect.get("fill") for rect in scratch_panels} == {"#B85A1E"}


def test_plain_language_labels_and_input_label() -> None:
    labels = texts(parse(network_diagram_svg(FRUITS, input_label=INPUT_LABELS["scenes"])))
    for expected in (
        "Complex image",
        "First look",
        "edges/colors",
        "Stage 1",
        "patterns",
        "Stage 2",
        "textures",
        "Stage 3",
        "object parts",
        "Stage 4",
        "full objects",
        "Summary",
        "all features",
        "Answer",
        "3 classes",
        "apple",
        "orange",
        "banana",
        "shortcut: each block also passes its input straight ahead",
        "highlighted = learns during training",
    ):
        assert expected in labels
    assert INPUT_LABELS == {
        "fruits": "Simple image",
        "scenes": "Complex image",
        "upload": "Your image",
    }


def test_pretrained_highlights_only_the_final_connections() -> None:
    svg = network_diagram_svg(FRUITS)
    labels = texts(parse(svg))
    assert "Pretrained: already trained, stays fixed" in labels
    assert "learns now" in labels
    assert "gray = already trained" in labels
    assert "From Scratch: the whole network learns" not in labels
    assert 'stroke="#DFE3E7"' in svg
    assert 'fill="#F2F3F4"' in svg


def test_from_scratch_highlights_the_whole_network() -> None:
    svg = network_diagram_svg(FRUITS, scratch=True)
    labels = texts(parse(svg))
    assert "From Scratch: the whole network learns" in labels
    assert "Pretrained: already trained, stays fixed" not in labels
    assert "gray = already trained" not in labels
    assert 'stroke="#DFE3E7"' not in svg
    assert 'fill="#F2F3F4"' not in svg


def test_output_count_follows_the_classes() -> None:
    for names, caption in (
        (("daisy",), "1 class"),
        (FRUITS, "3 classes"),
        (("a", "b", "c", "d", "e", "f"), "6 classes"),
    ):
        root = parse(network_diagram_svg(names))
        assert len(output_nodes(root)) == len(names)
        assert caption in texts(root)


def test_no_classes_shows_a_note_instead_of_nodes() -> None:
    root = parse(network_diagram_svg(()))
    assert output_nodes(root) == []
    labels = texts(root)
    assert "add classes" in labels
    assert "0 classes" in labels


def test_seven_and_eight_classes_each_get_their_own_node() -> None:
    for count in (7, 8):
        names = tuple(f"Class {index}" for index in range(1, count + 1))
        assert output_slots(names) == list(names)
        root = parse(network_diagram_svg(names))
        nodes = output_nodes(root)
        assert len(nodes) == count
        assert f"{count} classes" in texts(root)
        assert not any("more" in label for label in texts(root))
        # Neighbors keep a visible gap, and the stack stays above the Answer label.
        centers = sorted(float(node.get("cy", "0")) for node in nodes)
        radii = [float(node.get("r", "0")) for node in nodes]
        gaps = [b - a for a, b in zip(centers, centers[1:], strict=False)]
        assert min(gaps) >= max(radii) * 2 + 2
        assert centers[0] - radii[0] >= 22  # below the mode brackets at the top
        assert centers[-1] + radii[-1] <= 364  # above the "Answer" label


def test_more_than_eight_classes_are_capped_with_a_more_node() -> None:
    names = tuple(f"class {index}" for index in range(1, 11))
    assert output_slots(names) == [*names[:7], None]
    root = parse(network_diagram_svg(names))
    assert len(output_nodes(root)) == 8
    labels = texts(root)
    assert "+3 more" in labels
    assert "class 8" not in labels
    assert "10 classes" in labels


def test_long_class_names_are_cut_with_an_ellipsis() -> None:
    assert shorten("sunflowers") == "sunflowers"
    assert shorten("chrysanthemums") == "chrysanthem…"
    root = parse(network_diagram_svg(("chrysanthemums", "rose")))
    shown = [element.text for element in root.iter(f"{SVG}text")]
    shown += [child.tail for element in root.iter(f"{SVG}text") for child in element]
    assert "chrysanthem…" in shown
    titles = [element.text for element in root.iter(f"{SVG}title")]
    assert "chrysanthemums" in titles


def test_class_names_are_escaped_and_marker_ids_are_unique() -> None:
    svg = network_diagram_svg(("<b>cat</b>", "dog & co"), key="testing-network")
    assert "<b>cat</b>" not in svg
    assert "&lt;b&gt;cat&lt;/b&gt;" in svg
    assert "dog &amp; co" in svg
    assert 'id="ic-net-arrow-testing-network"' in svg
    parse(svg)


def test_diagram_scales_to_the_card_width() -> None:
    svg = network_diagram_svg(FRUITS)
    assert 'viewBox="0 0 1240 464"' in svg
    assert 'width="100%"' in svg


def test_neutral_diagram_has_no_learning_mode_highlighting() -> None:
    for count in (3, 8):
        names = tuple(f"Class {index}" for index in range(1, count + 1))
        for source, input_label in INPUT_LABELS.items():
            svg = network_diagram_svg(names, input_label=input_label, highlight="neutral")
            assert svg == network_diagram_svg(
                names, scratch=True, input_label=INPUT_LABELS[source], highlight="neutral"
            )
            root = parse(svg)
            labels = texts(root)
            assert input_label in labels
            assert f"{count} classes" in labels
            assert set(names) <= set(labels)
            for absent in (
                "Pretrained",
                "From Scratch",
                "already trained",
                "learns now",
                "highlighted =",
            ):
                assert absent not in svg
            for orange in ("#C46B2C", "#FBE3D2", "#B85A1E"):
                assert orange not in svg

            nodes = [
                circle for circle in root.iter(f"{SVG}circle") if circle.get("r") in ("20", "16")
            ]
            assert len(nodes) == 3 + 32 + 1 + count
            assert {(node.get("fill"), node.get("stroke")) for node in nodes} == {
                ("#DCE5EF", "#718AA3")
            }
            assert {
                (line.get("stroke"), line.get("stroke-width"))
                for line in root.iter(f"{SVG}line")
                if line.get("y1") != "422"
            } == {("#C3CFDB", "1.5")}
            arcs = [path for path in root.iter(f"{SVG}path") if path.get("marker-end")]
            assert len(arcs) == 9
            assert {arc.get("stroke") for arc in arcs} == {"#8CA0B3"}
            assert not [path for path in root.iter(f"{SVG}path") if " V 16 H " in path.get("d", "")]
            legend = [
                element.text for element in root.iter(f"{SVG}text") if element.get("y") == "448.0"
            ]
            assert legend == ["shortcut: each block also passes its input straight ahead"]
            panels = root.find(f"{SVG}g[@class='ic-stage-panels']")
            assert panels is not None
            assert len(panels) == 4
            assert {rect.get("fill") for rect in panels} == {"#EDF1F5"}
            assert root.get("viewBox") == "0 0 1240 464"
    for scratch in (False, True):
        assert network_diagram_svg(FRUITS, scratch=scratch) == network_diagram_svg(
            FRUITS, scratch=scratch, highlight="training"
        )


def test_neutral_diagram_escapes_class_names() -> None:
    svg = network_diagram_svg(("<b>cat</b>", "dog & co"), highlight="neutral")
    assert "<b>cat</b>" not in svg
    assert "&lt;b&gt;cat&lt;/b&gt;" in svg
    parse(svg)
