"""
Cut the playing cards out of the input photos.

Every input photo (or scan) shows a single card on a plain background. The outline of the card is
found with Canny edge detection on a downscaled copy, its four corners are located, and the card
is cut out of the full-resolution photo with a perspective warp, so it ends up upright and
rectangular even if it was photographed at an angle. The rounded corners are masked black. The
resulting card images are later pasted onto random backgrounds to generate the dataset (see
:mod:`shel.dataset`).
"""

from pathlib import Path

import cv2 as cv
import numpy as np
from tqdm import tqdm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
DETECTION_SIDE = 1000  # the outline is searched on a copy of this size, which is faster and robust
CARD_HEIGHT = 640  # pixels; cards are never pasted bigger than 80 % of a 640 px image
CORNER_RADIUS = 0.06  # of the card width


def list_images(directory: str | Path, recursive: bool = False) -> list[Path]:
    """Return all image files in a directory, sorted so that runs are reproducible."""
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in Path(directory).glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    return max(contours, key=cv.contourArea) if contours else None


def candidate_outlines(img: np.ndarray) -> list[np.ndarray]:
    """
    Return possible outlines of the card, found with different methods.

    Which method works depends on the background: edges work on plain backgrounds (scans), but a
    textured table (wood grain) produces edges everywhere. There, the card is found by its colour:
    it is brighter and much less saturated than the table.
    """
    side = max(img.shape[:2])
    close = np.ones((max(3, side // 50),) * 2, np.uint8)

    edges = cv.Canny(cv.GaussianBlur(cv.cvtColor(img, cv.COLOR_BGR2GRAY), (3, 3), 0), 50, 100)
    edges = cv.dilate(edges, np.ones((5, 5), np.uint8))  # close small gaps in the outline

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    white = cv.inRange(hsv, (0, 0, 140), (180, 70, 255))
    # opening cuts thin bridges to pale patches of the table, closing fills the artwork
    white = cv.morphologyEx(white, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    white = cv.morphologyEx(white, cv.MORPH_CLOSE, close)

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, bright = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    bright = cv.morphologyEx(bright, cv.MORPH_CLOSE, close)

    outlines = (_largest_contour(mask) for mask in (edges, white, bright))
    return [outline for outline in outlines if outline is not None]


def card_likeness(outline: np.ndarray, image_area: float) -> float:
    """Score how much an outline looks like a card: rectangular, with a card's aspect ratio."""
    (_, _), (width, height), _ = cv.minAreaRect(outline)
    if width * height < 0.01 * image_area or width * height > 0.95 * image_area:
        return 0.0
    aspect = min(width, height) / max(width, height)
    if not 0.4 <= aspect <= 0.8:  # playing cards are about twice as long as wide
        return 0.0
    # convex hull: colourful artwork at the card's edge may leave notches in the outline
    return cv.contourArea(cv.convexHull(outline)) / (width * height)  # 1.0 for a rectangle


def order_corners(corners: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    corners = corners.reshape(4, 2).astype(np.float32)
    total, diff = corners.sum(axis=1), np.diff(corners, axis=1).ravel()
    return np.array(
        [
            corners[np.argmin(total)],
            corners[np.argmin(diff)],
            corners[np.argmax(total)],
            corners[np.argmax(diff)],
        ]
    )


def find_card_corners(img: np.ndarray) -> np.ndarray:
    """Return the four corners of the card in the photo (in pixels of ``img``), ordered."""
    scale = min(1.0, DETECTION_SIDE / max(img.shape[:2]))
    small = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    image_area = small.shape[0] * small.shape[1]
    outlines = candidate_outlines(small)
    scores = [card_likeness(outline, image_area) for outline in outlines]
    if not scores or max(scores) < 0.8:
        raise ValueError("No card found in image")
    contour = outlines[int(np.argmax(scores))]
    hull = cv.convexHull(contour)
    corners = cv.approxPolyDP(hull, 0.02 * cv.arcLength(hull, True), True)
    if len(corners) != 4:  # e.g. very rounded corners: fall back to the enclosing rectangle
        corners = cv.boxPoints(cv.minAreaRect(contour))
    return order_corners(np.asarray(corners, np.float32) / scale)


def rounded_corner_mask(width: int, height: int) -> np.ndarray:
    """Return a mask of a card with rounded corners."""
    radius = max(1, int(CORNER_RADIUS * width))
    mask = np.zeros((height, width), np.uint8)
    cv.rectangle(mask, (radius, 0), (width - 1 - radius, height - 1), 255, -1)
    cv.rectangle(mask, (0, radius), (width - 1, height - 1 - radius), 255, -1)
    for x in (radius, width - 1 - radius):
        for y in (radius, height - 1 - radius):
            cv.circle(mask, (x, y), radius, 255, -1)
    return mask


def crop_card(img: np.ndarray) -> np.ndarray:
    """Return the card cut out of the photo, upright, with a black background at the corners."""
    top_left, top_right, bottom_right, bottom_left = find_card_corners(img)
    width = (np.linalg.norm(top_right - top_left) + np.linalg.norm(bottom_right - bottom_left)) / 2
    height = (np.linalg.norm(bottom_left - top_left) + np.linalg.norm(bottom_right - top_right)) / 2
    corners = np.array([top_left, top_right, bottom_right, bottom_left])
    if width > height:  # card lies sideways: start at another corner, so it ends up upright
        corners = np.roll(corners, -1, axis=0)
        width, height = height, width

    out_width = round(CARD_HEIGHT * width / height)
    target = np.array(
        [[0, 0], [out_width - 1, 0], [out_width - 1, CARD_HEIGHT - 1], [0, CARD_HEIGHT - 1]],
        np.float32,
    )
    warp = cv.getPerspectiveTransform(corners.astype(np.float32), target)
    card = cv.warpPerspective(img, warp, (out_width, CARD_HEIGHT), flags=cv.INTER_AREA)
    return cv.bitwise_and(card, card, mask=rounded_corner_mask(out_width, CARD_HEIGHT))


def process_photos(photos_dir: str | Path, output_dir: str | Path | None = None) -> Path:
    """
    Crop the cards of all photos in ``photos_dir`` and save them as ``<card name>.png``.

    The file name of each photo (without extension) is used as the card's class name. By default
    the cards are saved next to the input folder in ``<photos_dir>_processed``.
    Returns the output directory.
    """
    photos_dir = Path(photos_dir)
    output_dir = (
        Path(output_dir) if output_dir else photos_dir.with_name(photos_dir.name + "_processed")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in list_images(output_dir):  # e.g. cards of a photo that was renamed since
        stale.unlink()

    photo_paths = list_images(photos_dir)
    if not photo_paths:
        raise FileNotFoundError(f"No photos found in {photos_dir}")
    for photo_path in tqdm(photo_paths, desc="Cropping cards"):
        photo = cv.imread(str(photo_path))
        if photo is None:
            raise OSError(f"Could not read {photo_path}")
        # png: lossless, so the black corners stay exactly black
        cv.imwrite(str(output_dir / f"{photo_path.stem}.png"), crop_card(photo))
    return output_dir
