"""The built-in fruits and scenes are deterministic and legal training data."""

from __future__ import annotations

import hashlib
import io
import ssl
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageChops

from app import examples
from app.data import image_fingerprint, split_dataset
from app.examples import (
    BUILTIN_CLASS_SIZES,
    EXAMPLE_IMAGES_PER_CLASS,
    FRUIT_LABELS,
    PUBLIC_IMAGES_PER_CLASS,
    PUBLIC_LABELS,
    make_cifar_dataset,
    make_cifar_test_candidates,
    make_fruit_dataset,
    make_fruit_test_candidates,
    make_shape_dataset,
    make_shape_test_candidates,
    select_test_groups,
)


def test_shapes_are_stable_and_visibly_different() -> None:
    first = make_shape_dataset()
    second = make_shape_dataset()
    assert [group.label for group in first] == ["circle", "square", "triangle"]
    assert all(len(group.images) == EXAMPLE_IMAGES_PER_CLASS for group in first)
    assert first[0].images[0].size == second[0].images[0].size
    assert first[0].images[0].tobytes() == second[0].images[0].tobytes()
    assert first[0].images[0].tobytes() != first[0].images[1].tobytes()
    assert first[0].images[0].tobytes() != first[1].images[0].tobytes()


def test_shapes_can_be_split() -> None:
    split = split_dataset(make_shape_dataset(), 0.25, seed=0)
    assert split.class_names == ("circle", "square", "triangle")
    assert len(split.train_images) == 18
    assert len(split.val_images) == 6


def test_shape_tests_are_disjoint_and_replace_seen_examples_with_reserves() -> None:
    large = BUILTIN_CLASS_SIZES["Large"]
    training = make_shape_dataset(large)
    candidates = make_shape_test_candidates(large)
    seen = {image_fingerprint(image) for group in training for image in group.images}
    available = select_test_groups(candidates, frozenset(seen), images_per_class=large)
    first_test = image_fingerprint(available[0].images[0])
    seen.add(first_test)
    groups = select_test_groups(candidates, frozenset(seen), images_per_class=large)
    assert [group.label for group in groups] == [group.label for group in training]
    assert [len(group.images) for group in groups] == [100, 100, 100]
    heldout = [image_fingerprint(image) for group in groups for image in group.images]
    assert len(set(heldout)) == 300 and not set(heldout) & seen
    for size in (10, 50):
        smaller = select_test_groups(candidates, frozenset(seen), images_per_class=size)
        assert [group.images for group in smaller] == [group.images[:size] for group in groups]
    exhausted = frozenset(
        image_fingerprint(image) for group in candidates for image in group.images
    )
    assert not any(
        group.images for group in select_test_groups(candidates, exhausted, images_per_class=10)
    )


def test_public_test_candidates_are_loaded_from_the_official_test_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCIFAR10:
        class_to_idx = {label: index for index, label in enumerate(PUBLIC_LABELS)}

        def __init__(self, *, root: str, train: bool, download: bool):
            assert Path(root) == tmp_path
            assert not train and not download

        def __getitem__(self, index: int):
            target = next(
                self.class_to_idx[label]
                for label, indexes in examples._CIFAR_TEST_INDEXES.items()
                if index in indexes
            )
            color = (index >> 8, index % 256, target)
            return Image.new("RGB", (32, 32), color), target

    monkeypatch.setattr("torchvision.datasets.CIFAR10", FakeCIFAR10)
    candidates = make_cifar_test_candidates(str(tmp_path))
    groups = select_test_groups(candidates, frozenset(), images_per_class=100)
    assert [(group.label, len(group.images)) for group in groups] == [
        (label, 100) for label in PUBLIC_LABELS
    ]
    assert all(len(group.images) > 100 for group in candidates)


@pytest.mark.parametrize("explicit_root", [True, False])
def test_public_cifar_subset_is_labeled_and_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_root: bool
) -> None:
    local_cache = tmp_path / "lab-cache"
    monkeypatch.setenv("IMAGE_CLASSIFIER_LAB_CACHE_DIR", str(local_cache))
    expected_root = tmp_path if explicit_root else local_cache / "cifar10"

    class FakeCIFAR10:
        class_to_idx = {
            "airplane": 0,
            "automobile": 1,
            "bird": 2,
        }

        def __init__(self, *, root, **_kwargs):
            assert Path(root) == expected_root
            self.targets = [0] * 30 + [1] * 30 + [2] * 30

        def __getitem__(self, index):
            color = (index * 3 % 256, index * 5 % 256, index * 7 % 256)
            return Image.new("RGB", (32, 32), color), self.targets[index]

    with patch("torchvision.datasets.CIFAR10", FakeCIFAR10):
        first = make_cifar_dataset(
            images_per_class=PUBLIC_IMAGES_PER_CLASS,
            seed=0,
            root=str(tmp_path) if explicit_root else None,
        )
        second = make_cifar_dataset(
            images_per_class=PUBLIC_IMAGES_PER_CLASS,
            seed=0,
            root=str(tmp_path) if explicit_root else None,
        )

    assert [group.label for group in first] == list(PUBLIC_LABELS)
    assert all(len(group.images) == PUBLIC_IMAGES_PER_CLASS for group in first)
    assert first[0].images[0].tobytes() == second[0].images[0].tobytes()


ARCHIVE = b"cifar archive bytes"


class MissingCIFAR10:
    """Stands in for torchvision's CIFAR10: absent until the archive is extracted."""

    filename = "cifar-10-python.tar.gz"
    url = "https://example.test/cifar-10-python.tar.gz"
    tgz_md5 = hashlib.md5(ARCHIVE).hexdigest()

    def __init__(self, root: str, train: bool, download: bool) -> None:
        assert download is False
        if not (Path(root) / "extracted").is_dir():
            raise RuntimeError("Dataset not found or corrupted.")


def test_cifar_download_uses_a_verifying_context_and_extracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contexts: list[object] = []

    def fake_urlopen(
        request: urllib.request.Request, *, context: object, timeout: int
    ) -> io.BytesIO:
        assert request.full_url == MissingCIFAR10.url
        contexts.append(context)
        return io.BytesIO(ARCHIVE)

    def fake_extract(archive: str, root: str) -> None:
        assert Path(archive).read_bytes() == ARCHIVE
        (Path(root) / "extracted").mkdir()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with (
        patch("torchvision.datasets.CIFAR10", MissingCIFAR10),
        patch("torchvision.datasets.utils.extract_archive", fake_extract),
    ):
        dataset = examples._open_cifar(tmp_path)

    assert isinstance(dataset, MissingCIFAR10)
    assert len(contexts) == 1
    assert isinstance(contexts[0], ssl.SSLContext)
    assert contexts[0].verify_mode == ssl.CERT_REQUIRED
    assert not list(tmp_path.glob("*.part"))


def test_a_corrupt_cifar_download_is_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"cut"))
    with (
        patch("torchvision.datasets.CIFAR10", MissingCIFAR10),
        pytest.raises(RuntimeError, match="incomplete"),
    ):
        examples._open_cifar(tmp_path)
    assert not (tmp_path / MissingCIFAR10.filename).exists()
    assert not list(tmp_path.glob("*.part"))


def test_fruits_are_stable_and_vary_within_each_class() -> None:
    first = make_fruit_dataset()
    second = make_fruit_dataset()
    assert [group.label for group in first] == ["apple", "orange", "banana"] == list(FRUIT_LABELS)
    assert all(len(group.images) == EXAMPLE_IMAGES_PER_CLASS for group in first)
    for group, again in zip(first, second, strict=True):
        assert all(image.size == (224, 224) for image in group.images)
        assert [image.tobytes() for image in group.images] == [
            image.tobytes() for image in again.images
        ]
        assert len({image.tobytes() for image in group.images}) == len(group.images)
    drawings = {group.images[0].tobytes() for group in first}
    assert len(drawings) == 3


def test_apples_have_a_stem_and_leaf_and_oranges_are_plain() -> None:
    def measure(image: Image.Image) -> tuple[int, bool]:
        background = image.getpixel((0, 0))
        box = ImageChops.difference(image, Image.new("RGB", image.size, background)).getbbox()
        assert box is not None
        body_top = next(
            y
            for y in range(image.height)
            if any(
                (pixel := image.getpixel((x, y)))[0] > 150 and pixel[0] > pixel[2] + 80
                for x in range(image.width)
            )
        )
        colors = image.getcolors(image.width * image.height) or []
        green = any(g > r + 30 and g > b + 30 for _, (r, g, b) in colors)
        return body_top - box[1], green

    for groups in (make_fruit_dataset(), make_fruit_test_candidates(4)):
        apples, oranges, _bananas = groups
        for image in apples.images:
            above_body, green = measure(image)
            # The stem rises above the body, and the leaf is green.
            assert above_body > 20
            assert green
        for image in oranges.images:
            above_body, green = measure(image)
            # Nothing but the outline sits above a plain round orange.
            assert above_body <= 10
            assert not green


def test_fruits_can_be_split() -> None:
    split = split_dataset(make_fruit_dataset(), 0.25, seed=0)
    assert split.class_names == ("apple", "orange", "banana")
    assert len(split.train_images) == 18
    assert len(split.val_images) == 6


def test_fruit_tests_are_disjoint_and_replace_seen_examples_with_reserves() -> None:
    large = BUILTIN_CLASS_SIZES["Large"]
    training = make_fruit_dataset(large)
    candidates = make_fruit_test_candidates(large)
    seen = {image_fingerprint(image) for group in training for image in group.images}
    available = select_test_groups(candidates, frozenset(seen), images_per_class=large)
    seen.add(image_fingerprint(available[0].images[0]))
    groups = select_test_groups(candidates, frozenset(seen), images_per_class=large)
    assert [group.label for group in groups] == [group.label for group in training]
    assert [len(group.images) for group in groups] == [100, 100, 100]
    heldout = [image_fingerprint(image) for group in groups for image in group.images]
    assert len(set(heldout)) == 300 and not set(heldout) & seen
