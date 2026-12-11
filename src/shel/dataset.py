"""
Generate a synthetic object detection dataset in the YOLO format.

Each image consists of a random background (a texture from the Describing Textures Dataset) with
a random number of playing cards pasted on it. Which kinds of variation are added can be switched
on and off (see :class:`Augmentations`), so their effect on the trained model can be measured:

* **overlap**: cards may lie on top of each other and stick out of the image
* **rotation**: cards are rotated by a random angle (otherwise they stay upright)
* **lighting**: every card gets a random brightness and contrast, and the whole image gets uneven
  lighting, a soft shadow and a colour cast
* **camera**: cards are slightly tilted (perspective), and the image gets blur, sensor noise and
  JPEG artefacts

Labels are computed from the *visible* part of every card: cards that are hidden by other cards
for the most part are not labelled, and boxes only cover what can be seen.

The result is a directory that can be passed straight to ``YOLO.train(data=<dir>/data.yaml)``::

    <output_dir>/
        data.yaml
        train/images/0.jpg   train/labels/0.txt
        val/...
        test/...
"""

import multiprocessing
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import imutils
import numpy as np
from tqdm import tqdm

from shel import photo_preparation

IMAGE_SIZE = 640  # default YOLO input size
SPLITS = {"train": 0.80, "val": 0.15, "test": 0.05}
MIN_VISIBLE = 0.3  # cards with less of their area visible get no label
MAX_PLACEMENT_TRIES = 50
HELD_OUT_EVERY = 7  # every 7th background category is reserved for the realistic test set


@dataclass(frozen=True)
class Augmentations:
    """Which kinds of variation are added to the generated images."""

    overlap: bool = True
    rotation: bool = True
    lighting: bool = True
    camera: bool = True
    min_size: float = 0.1  # card height relative to the image height
    max_size: float = 0.7

    def __post_init__(self) -> None:
        if not 0 < self.min_size <= self.max_size <= 1:
            raise ValueError("Expected 0 < min_size <= max_size <= 1")


@dataclass(frozen=True)
class Card:
    image: np.ndarray  # upright, cut out with black corners (see photo_preparation)
    class_id: int


@dataclass(frozen=True)
class Placement:
    """Where a card was pasted: top-left corner (may lie outside the image) and its mask."""

    x: int
    y: int
    mask: np.ndarray


def transform_card(
    card: np.ndarray, size: float, augment: Augmentations, rng: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    """Return the scaled, tilted, rotated and re-lit card together with its mask."""
    height = max(8, int(size * IMAGE_SIZE))
    width = max(4, round(height * card.shape[1] / card.shape[0]))
    card = cv.resize(card, (width, height), interpolation=cv.INTER_AREA)
    mask = photo_preparation.rounded_corner_mask(width, height)

    if augment.camera:  # seen slightly from the side: move the corners a bit
        corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        jitter = 0.08 * min(width, height)
        moved = corners + np.float32(
            [[rng.uniform(-jitter, jitter) for _ in range(2)] for _ in range(4)]
        )
        moved -= moved.min(axis=0)
        out_size = (int(np.ceil(moved[:, 0].max())) + 1, int(np.ceil(moved[:, 1].max())) + 1)
        warp = cv.getPerspectiveTransform(corners, moved)
        card = cv.warpPerspective(card, warp, out_size)
        mask = cv.warpPerspective(mask, warp, out_size, flags=cv.INTER_NEAREST)

    if augment.rotation:
        angle = rng.uniform(0, 360)
        card = imutils.rotate_bound(card, angle)
        mask = imutils.rotate_bound(mask, angle)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    if augment.lighting:  # cards catch the light differently
        card = cv.convertScaleAbs(card, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-40, 40))
    return card, mask


def overlaps_any(x: int, y: int, mask: np.ndarray, placements: Sequence[Placement]) -> bool:
    height, width = mask.shape
    for other in placements:
        other_height, other_width = other.mask.shape
        overlap_x = x < other.x + other_width and other.x < x + width
        if overlap_x and y < other.y + other_height and other.y < y + height:
            return True
    return False


def find_position(
    mask: np.ndarray, placements: Sequence[Placement], overlap: bool, rng: random.Random
) -> tuple[int, int] | None:
    """
    Return a random top-left position for a card, or ``None`` if there is no free spot.

    With ``overlap`` the card's centre can be anywhere, so it may stick out of the image and lie
    on top of other cards. Otherwise it has to fit completely, next to the other cards.
    """
    height, width = mask.shape
    for _ in range(MAX_PLACEMENT_TRIES):
        if overlap:
            x = rng.randint(0, IMAGE_SIZE - 1) - width // 2
            y = rng.randint(0, IMAGE_SIZE - 1) - height // 2
            return x, y
        if width > IMAGE_SIZE or height > IMAGE_SIZE:
            return None
        x, y = rng.randint(0, IMAGE_SIZE - width), rng.randint(0, IMAGE_SIZE - height)
        if not overlaps_any(x, y, mask, placements):
            return x, y
    return None


def paste(
    image: np.ndarray, owner: np.ndarray, card: np.ndarray, placement: Placement, index: int
) -> None:
    """Paste the card onto the image (in place) and mark its pixels in ``owner`` with ``index``."""
    height, width = placement.mask.shape
    # the part of the card that lies inside the image
    x0, y0 = max(0, placement.x), max(0, placement.y)
    x1, y1 = min(IMAGE_SIZE, placement.x + width), min(IMAGE_SIZE, placement.y + height)
    if x0 >= x1 or y0 >= y1:
        return
    rows = slice(y0 - placement.y, y1 - placement.y)
    cols = slice(x0 - placement.x, x1 - placement.x)
    card_part, mask_part = card[rows, cols], placement.mask[rows, cols]

    alpha = cv.GaussianBlur(mask_part, (3, 3), 0)[..., None] / 255.0  # soft, anti-aliased edge
    area = image[y0:y1, x0:x1]
    image[y0:y1, x0:x1] = (alpha * card_part + (1 - alpha) * area).astype(np.uint8)
    owner[y0:y1, x0:x1][mask_part > 127] = index


def visible_boxes(
    owner: np.ndarray, placements: Sequence[Placement]
) -> list[tuple[int, int, int, int] | None]:
    """
    Return the box (x_min, y_min, x_max, y_max) of the visible part of every card.

    ``None`` for cards of which less than :data:`MIN_VISIBLE` of their area can be seen, because
    they are covered by other cards or stick out of the image.
    """
    boxes = []
    for index, placement in enumerate(placements):
        visible = owner == index
        area = np.count_nonzero(placement.mask > 127)
        if np.count_nonzero(visible) < MIN_VISIBLE * area:
            boxes.append(None)
            continue
        ys, xs = np.nonzero(visible)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return boxes


def light_image(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Add uneven lighting, a soft shadow and a colour cast to the whole image."""
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32) / IMAGE_SIZE
    angle = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(angle) * (xx - 0.5) + np.sin(angle) * (yy - 0.5)) + 0.5
    start, end = rng.uniform(0.5, 1.2), rng.uniform(0.5, 1.2)
    light = start + (end - start) * ramp

    if rng.random() < 0.5:  # a shadow, e.g. of a hand or the camera
        shadow = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        center = (rng.randint(0, IMAGE_SIZE), rng.randint(0, IMAGE_SIZE))
        axes = (rng.randint(80, 320), rng.randint(80, 320))
        cv.ellipse(shadow, center, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        shadow = cv.GaussianBlur(shadow, (0, 0), sigmaX=rng.uniform(15, 50))
        light *= 1 - rng.uniform(0.3, 0.5) * shadow

    cast = np.float32([rng.uniform(0.85, 1.15) for _ in range(3)])  # colour of the light
    lit = image.astype(np.float32) * light[..., None] * cast
    return np.clip(lit, 0, 255).astype(np.uint8)


def camera_effects(
    image: np.ndarray, rng: random.Random, np_rng: np.random.Generator
) -> np.ndarray:
    """Add blur, sensor noise and JPEG compression artefacts."""
    if rng.random() < 0.5:
        image = cv.GaussianBlur(image, (0, 0), sigmaX=rng.uniform(0.3, 1.5))
    noise = np_rng.normal(0, rng.uniform(0, 8), image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    _, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
    return cv.imdecode(encoded, cv.IMREAD_COLOR)


def compose_image(
    background: np.ndarray,
    cards: Sequence[Card],
    augment: Augmentations,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Paste the cards onto the background. Returns the image and its labels in YOLO format."""
    image = background.copy()
    owner = np.full((IMAGE_SIZE, IMAGE_SIZE), -1, np.int16)  # which card is visible where
    placements: list[Placement] = []
    pasted: list[Card] = []
    for card in cards:
        transformed, mask = transform_card(
            card.image, rng.uniform(augment.min_size, augment.max_size), augment, rng
        )
        position = find_position(mask, placements, augment.overlap, rng)
        if position is None:
            continue  # no free spot left: skip the card
        placement = Placement(*position, mask)
        paste(image, owner, transformed, placement, len(placements))
        placements.append(placement)
        pasted.append(card)

    if augment.lighting:
        image = light_image(image, rng)
    if augment.camera:
        image = camera_effects(image, rng, np_rng)

    lines = []
    for card, box in zip(pasted, visible_boxes(owner, placements), strict=True):
        if box is None:
            continue
        x_min, y_min, x_max, y_max = box
        center_x, center_y = (x_min + x_max) / 2 / IMAGE_SIZE, (y_min + y_max) / 2 / IMAGE_SIZE
        width, height = (x_max - x_min) / IMAGE_SIZE, (y_max - y_min) / IMAGE_SIZE
        lines.append(f"{card.class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
    return image, "".join(lines)


def load_backgrounds(backgrounds_dir: str | Path, part: str = "all") -> list[Path]:
    """
    Return the background images, searched recursively.

    The images are grouped by their folder (the DTD has one folder per texture category). Every
    :data:`HELD_OUT_EVERY`-th category is reserved for the realistic test set (``part="test"``), so
    that set shows backgrounds the models have never seen; ``part="train"`` returns the others.
    """
    paths = photo_preparation.list_images(backgrounds_dir, recursive=True)
    if not paths:
        raise FileNotFoundError(f"No background images found in {backgrounds_dir}")
    if part not in ("all", "train", "test"):
        raise ValueError(f"Unknown part {part!r}, expected 'all', 'train' or 'test'")
    if part == "all":
        return paths
    categories = sorted({path.parent for path in paths})
    held_out = {category for i, category in enumerate(categories) if i % HELD_OUT_EVERY == 3}
    if not held_out or len(held_out) == len(categories):
        raise ValueError("Need several background folders to hold some out for testing")
    return [path for path in paths if (path.parent in held_out) == (part == "test")]


def random_background(paths: Sequence[Path], rng: random.Random) -> np.ndarray:
    """Return a random, readable background resized to the YOLO input size."""
    for _ in range(MAX_PLACEMENT_TRIES):
        background = cv.imread(str(rng.choice(paths)))
        if background is not None:
            return cv.resize(background, (IMAGE_SIZE, IMAGE_SIZE))
    raise OSError("Could not read any background image")


def load_cards(cards_dir: str | Path) -> tuple[list[Card], list[str]]:
    """Return all card images with their class id, and the class names (from the file names)."""
    paths = photo_preparation.list_images(cards_dir)
    if not paths:
        raise FileNotFoundError(f"No card images found in {cards_dir}")
    names = [path.stem for path in paths]
    cards = [Card(cv.imread(str(path)), class_id) for class_id, path in enumerate(paths)]
    return cards, names


def write_yaml(output_dir: Path, class_names: Sequence[str], splits: dict[str, float]) -> None:
    """Write the dataset description that YOLO needs (every split falls back to the test set)."""
    fallback = next(iter(splits))
    paths = {split: f"{split if split in splits else fallback}/images" for split in SPLITS}
    lines = [
        f"path: {output_dir.resolve()}",
        *(f"{split}: {path}" for split, path in paths.items()),
        "names:",
        *(f"  {class_id}: {name}" for class_id, name in enumerate(class_names)),
    ]
    (output_dir / "data.yaml").write_text("\n".join(lines) + "\n")


def split_for(index: int, number_of_images: int, splits: dict[str, float]) -> str:
    total = 0.0
    for split, fraction in splits.items():
        total += fraction
        if index < total * number_of_images:
            return split
    return split


@dataclass(frozen=True)
class _Job:
    backgrounds: list[Path]
    cards: list[Card]
    max_cards: int
    augment: Augmentations
    seed: int


_job: _Job | None = None


def _init_worker(job: _Job) -> None:
    global _job
    _job = job
    cv.setNumThreads(1)  # the processes already use all cores


def _generate_one(target: tuple[int, Path]) -> None:
    index, split_dir = target
    assert _job is not None
    rng = random.Random(_job.seed * 1_000_003 + index)
    np_rng = np.random.default_rng([_job.seed, index])
    background = random_background(_job.backgrounds, rng)
    selected = rng.sample(_job.cards, rng.randint(1, _job.max_cards))
    image, labels = compose_image(background, selected, _job.augment, rng, np_rng)
    cv.imwrite(str(split_dir / "images" / f"{index}.jpg"), image, [cv.IMWRITE_JPEG_QUALITY, 95])
    (split_dir / "labels" / f"{index}.txt").write_text(labels)


def generate_dataset(
    backgrounds_dir: str | Path,
    photos_dir: str | Path,
    output_dir: str | Path,
    number_of_images: int,
    max_number_of_cards_per_image: int = 6,
    augment: Augmentations = Augmentations(),  # noqa: B008 (immutable)
    seed: int = 42,
    backgrounds: str = "train",
    splits: dict[str, float] = SPLITS,  # noqa: B006 (never modified)
) -> Path:
    """
    Generate a dataset to train, validate and test a YOLO model.

    Args:
        backgrounds_dir: folder (searched recursively) with background images
        photos_dir: folder with one photo per card, named after the card (e.g. ``hu.jpg``)
        output_dir: where the dataset is written to
        number_of_images: total number of images, divided according to ``splits``
        max_number_of_cards_per_image: each image gets between 1 and this many cards
        augment: which kinds of variation to add
        seed: random seed, the same seed and inputs always produce the same dataset
        backgrounds: ``"train"``, ``"test"`` (held-out categories) or ``"all"`` backgrounds
        splits: fraction of the images per split, e.g. ``{"test": 1.0}`` for a test set only

    Returns the output directory.
    """
    output_dir = Path(output_dir)

    cards_dir = photo_preparation.process_photos(photos_dir)
    cards, class_names = load_cards(cards_dir)
    if max_number_of_cards_per_image > len(cards):
        raise ValueError(f"Only {len(cards)} different cards available")
    background_paths = load_backgrounds(backgrounds_dir, backgrounds)

    for split in splits:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    write_yaml(output_dir, class_names, splits)

    job = _Job(background_paths, cards, max_number_of_cards_per_image, augment, seed)
    targets = [
        (index, output_dir / split_for(index, number_of_images, splits))
        for index in range(number_of_images)
    ]
    # every image has its own random generator, so the result does not depend on the order
    # "spawn": forking a process that already uses OpenCV's threads can deadlock
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=context, initializer=_init_worker, initargs=(job,)) as pool:
        work = pool.map(_generate_one, targets, chunksize=64)
        for _ in tqdm(work, total=number_of_images, desc="Generating images"):
            pass
    return output_dir
