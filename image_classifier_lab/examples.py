"""Built-in datasets so the app can be tried without any photos.

The shapes are synthetic: circles, squares, and triangles on a light
background. Color and shape both differ, on purpose: a short run should move
the curves, and a person can see at a glance which class is which. These are
drawings, not a benchmark. The built-in images are a small labeled subset of
the public CIFAR-10 dataset, downloaded once and cached.
"""

from __future__ import annotations

import os
import random
import shutil
import ssl
import tempfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from image_classifier_lab.data import IMAGE_SIZE, LabeledImages, image_fingerprint
from image_classifier_lab.errors import DatasetError

EXAMPLE_IMAGES_PER_CLASS = 8
_EXAMPLE_SEED = 0
PUBLIC_IMAGES_PER_CLASS = 24
PUBLIC_LABELS = ("airplane", "automobile", "bird")
BUILTIN_CLASS_SIZES = {"Small": 10, "Medium": 50, "Large": 100}
_TEST_SHAPE_SEED = 1
# Representative views from the official test split, followed by reserves.
# fmt: off
_CIFAR_TEST_INDEXES = {
    "airplane": (
        9602, 9181, 27, 928, 6187, 944, 4167, 90, 9912, 9075, 6812, 8777,
        9872, 1617, 2724, 6480, 9802, 4287, 1744, 235, 4181, 4824, 2956,
        1879, 5255, 7684, 6349, 7419, 1485, 1652, 9956, 6081, 9193, 1555, 382,
        8903, 4387, 5093, 4453, 3184, 9544, 1197, 3302, 2979, 2411,
        6302, 1018, 9991, 5126, 5806, 9235, 1161, 4817, 6623, 7869, 2434,
        6091, 4102, 814, 6923, 7146, 6583, 1851, 1365, 1203, 7436, 44,
        5310, 7511, 8554, 9699, 3258, 774, 3425, 8592, 5077, 8031, 6953, 2368,
        1714, 3338, 9849, 5571, 257, 5626, 8961, 9749, 5189, 7165, 5787, 4216,
        244, 2166, 8387, 1902, 9860, 946, 3511, 8694, 6476, 2792, 9724, 4763,
        9493, 7871, 6808, 4854, 7698, 1266, 1023, 3412, 423, 4419, 297,
        7513, 5585, 9841, 7428, 4666, 4748, 2341, 527, 6877, 298, 763,
        5997, 3792, 1152, 9642, 8856, 3024, 7877, 1898, 169, 9495, 5827, 2192,
        2951, 1027, 6676,
    ),
    "automobile": (
        1904, 9894, 7359, 7480, 8498, 6410, 7008, 4236, 6159, 3153, 5887, 5214,
        9813, 1517, 2872, 6577, 9739, 4274, 1740, 286, 4170, 3389, 4790, 3027,
        1829, 5125, 7728, 6417, 7483, 1464, 1564, 9907, 6100, 9145, 546,
        4949, 8678, 4379, 4973, 4466, 3285, 5201, 9520, 1335, 3407, 3066, 2484,
        6301, 1156, 9998, 4980, 5723, 9178, 1288, 4773, 1549, 6728, 7973, 6940,
        2520, 3028, 6117, 4059, 953, 7035, 7276, 6659, 1810, 1412, 1340, 7487,
        81, 7570, 8494, 9634, 3239, 3370, 906, 3527, 8503, 4954, 8107, 7063,
        2393, 1621, 3471, 9803, 5422, 997, 325, 5472, 8772, 9687, 5048,
        7309, 5678, 4212, 305, 2206, 8356, 1880, 9811, 1061, 3632, 8522, 6566,
        2916, 9663, 4721, 8813, 9421, 7986, 6915, 4806, 6, 7759, 1372, 1174,
        3517, 622, 4425, 414, 7572, 5449, 9797, 7484, 4613, 4689, 5061, 2378,
        753, 7013, 439, 894, 5905, 3838, 1270, 9593, 8623, 3080, 7997, 1850,
        204, 9427, 5741, 2224, 3020, 1182,
    ),
    "bird": (
        9481, 3801, 2920, 1151, 391, 813, 1367, 2193, 9034, 4136, 3991, 1240,
        9831, 1581, 2625, 6458, 9746, 3969, 1768, 248, 3844, 4534, 2746,
        1918, 5042, 7624, 6272, 7366, 1505, 9959, 6046, 9088, 1515,
        4775, 8768, 4108, 4811, 4174, 2997, 5133, 9467, 1321, 3146, 2811, 2359,
        6230, 1083, 4842, 5714, 9108, 1257, 4522, 1610, 6595, 7849, 6777,
        2363, 2751, 6066, 3741, 6925, 6533, 1876, 1451, 7425,
        70, 5169, 7488, 8473, 9638, 2977, 3076, 758, 3281, 8542, 4782, 7993,
        6939, 2312, 1709, 3174, 9783, 5453, 846, 291, 5533, 8853, 9688, 4903,
        7206, 5705, 3905, 266, 2146, 8318, 1921, 9825, 980, 3401, 8578, 6457,
        2673, 9681, 4438, 9381, 7855, 6773, 4541, 25, 7657, 1356, 1099,
        3250, 450, 357, 7494, 5492, 7375, 4366, 4429, 4995, 2301,
        374, 754, 5837, 3593, 1254, 9573, 8720, 2839, 7858, 1920,
        149, 9397, 5738, 2170, 2742, 1110,
    ),
}
# fmt: on
_DOWNLOAD_TIMEOUT_SECONDS = 60


def make_cifar_dataset(
    images_per_class: int = PUBLIC_IMAGES_PER_CLASS,
    seed: int = _EXAMPLE_SEED,
    root: str | None = None,
) -> list[LabeledImages]:
    """Load a small, deterministically selected subset of labeled CIFAR-10 images."""
    if isinstance(images_per_class, bool) or not isinstance(images_per_class, int):
        raise ValueError("images_per_class must be an integer.")
    if images_per_class < 2:
        raise ValueError("images_per_class must be at least 2.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    dataset = _open_cifar(_cifar_root(root))
    label_indexes = {label: dataset.class_to_idx[label] for label in PUBLIC_LABELS}
    rng = random.Random(seed)
    groups: list[LabeledImages] = []
    for label in PUBLIC_LABELS:
        indexes = [
            index
            for index, sample_label in enumerate(dataset.targets)
            if sample_label == label_indexes[label]
        ]
        rng.shuffle(indexes)
        selected = indexes[:images_per_class]
        if len(selected) < images_per_class:
            raise RuntimeError(f"CIFAR-10 did not provide {images_per_class} images for {label}.")
        images = tuple(dataset[index][0].convert("RGB") for index in selected)
        groups.append(LabeledImages(label, images))
    return groups


def make_cifar_test_candidates(root: str | None = None) -> list[LabeledImages]:
    dataset = _open_cifar(_cifar_root(root), train=False)
    groups: list[LabeledImages] = []
    for label, indexes in _CIFAR_TEST_INDEXES.items():
        expected = dataset.class_to_idx[label]
        images: list[Image.Image] = []
        for index in indexes:
            image, target = dataset[index]
            if target != expected:
                raise DatasetError(f"CIFAR-10 test image {index} did not match '{label}'.")
            images.append(image.convert("RGB"))
        groups.append(LabeledImages(label, tuple(images)))
    return groups


def _cifar_root(root: str | None) -> Path:
    if root:
        return Path(root)
    if local_cache := os.environ.get("IMAGE_CLASSIFIER_LAB_CACHE_DIR"):
        return Path(local_cache) / "cifar10"
    return Path.home() / ".cache" / "imagepro"


def _open_cifar(root: Path, *, train: bool = True) -> Any:
    """Open one CIFAR-10 split, downloading and extracting the shared archive on first use."""
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import check_integrity, extract_archive

    try:
        return CIFAR10(root=str(root), train=train, download=False)
    except RuntimeError:
        pass
    archive = root / CIFAR10.filename
    if not check_integrity(str(archive), CIFAR10.tgz_md5):
        _download(CIFAR10.url, archive)
        if not check_integrity(str(archive), CIFAR10.tgz_md5):
            archive.unlink(missing_ok=True)
            raise RuntimeError("The CIFAR-10 download was incomplete. Try again.")
    extract_archive(str(archive), str(root))
    return CIFAR10(root=str(root), train=train, download=False)


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=destination.parent, suffix=".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "imagepro"})
        with (
            os.fdopen(handle, "wb") as file,
            urllib.request.urlopen(
                request, context=https_context(), timeout=_DOWNLOAD_TIMEOUT_SECONDS
            ) as response,
        ):
            shutil.copyfileobj(response, file, length=1 << 20)
        os.replace(partial, destination)
    finally:
        Path(partial).unlink(missing_ok=True)


def https_context() -> ssl.SSLContext:
    """The system's trusted certificates plus certifi's bundle.

    The python.org build of Python for macOS ships without trusted roots until
    its Install Certificates script is run, so the default context alone fails.
    """
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def make_shape_dataset(
    images_per_class: int = EXAMPLE_IMAGES_PER_CLASS,
    image_size: int = IMAGE_SIZE,
    seed: int = _EXAMPLE_SEED,
) -> list[LabeledImages]:
    """Build the three shape classes. The same seed redraws the same pictures."""
    if isinstance(images_per_class, bool) or not isinstance(images_per_class, int):
        raise ValueError("images_per_class must be an integer.")
    if images_per_class < 2:
        raise ValueError("images_per_class must be at least 2.")
    if image_size < 32:
        raise ValueError("image_size must be at least 32.")
    rng = random.Random(seed)
    drawers = (
        ("circle", _draw_circle, (176, 48, 42)),
        ("square", _draw_square, (32, 86, 150)),
        ("triangle", _draw_triangle, (36, 122, 70)),
    )
    groups: list[LabeledImages] = []
    for label, drawer, color in drawers:
        images = tuple(drawer(rng, image_size, color) for _ in range(images_per_class))
        groups.append(LabeledImages(label, images))
    return groups


def make_shape_test_candidates(images_per_class: int) -> list[LabeledImages]:
    reserves = max(4, images_per_class // 3)
    return make_shape_dataset(images_per_class=images_per_class + reserves, seed=_TEST_SHAPE_SEED)


def select_test_groups(
    candidates: Sequence[LabeledImages], excluded: frozenset[bytes], *, images_per_class: int
) -> list[LabeledImages]:
    """Take the requested number of unseen examples per class when available."""
    seen = set(excluded)
    groups: list[LabeledImages] = []
    for group in candidates:
        images: list[Image.Image] = []
        for image in group.images:
            fingerprint = image_fingerprint(image)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            images.append(image)
            if len(images) == images_per_class:
                break
        groups.append(LabeledImages(group.label, tuple(images)))
    return groups


def _canvas(rng: random.Random, size: int) -> Image.Image:
    shade = rng.randint(236, 248)
    return Image.new("RGB", (size, size), (shade, shade, shade))


def _center(rng: random.Random, size: int) -> tuple[int, int]:
    jitter = int(size * 0.08)
    mid = size // 2
    return (
        rng.randint(mid - jitter, mid + jitter),
        rng.randint(mid - jitter, mid + jitter),
    )


def _radius(rng: random.Random, size: int) -> int:
    return rng.randint(int(size * 0.22), int(size * 0.34))


def _draw_circle(
    rng: random.Random,
    size: int,
    color: tuple[int, int, int],
) -> Image.Image:
    image = _canvas(rng, size)
    draw = ImageDraw.Draw(image)
    cx, cy = _center(rng, size)
    radius = _radius(rng, size)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color)
    return image


def _draw_square(
    rng: random.Random,
    size: int,
    color: tuple[int, int, int],
) -> Image.Image:
    image = _canvas(rng, size)
    draw = ImageDraw.Draw(image)
    cx, cy = _center(rng, size)
    half = _radius(rng, size)
    draw.rectangle((cx - half, cy - half, cx + half, cy + half), fill=color)
    return image


def _draw_triangle(
    rng: random.Random,
    size: int,
    color: tuple[int, int, int],
) -> Image.Image:
    image = _canvas(rng, size)
    draw = ImageDraw.Draw(image)
    cx, cy = _center(rng, size)
    radius = _radius(rng, size)
    points = [
        (cx, cy - radius),
        (cx - int(radius * 0.92), cy + int(radius * 0.78)),
        (cx + int(radius * 0.92), cy + int(radius * 0.78)),
    ]
    draw.polygon(points, fill=color)
    return image
