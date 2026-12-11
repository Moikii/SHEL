import shutil
from pathlib import Path

import cv2 as cv
import pytest

from shel import dataset, photo_preparation

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def photos(tmp_path):
    """Copy the test photo, since the cut-out cards are written next to the photos."""
    shutil.copytree(DATA_DIR / "test_photos", tmp_path / "photos")
    return tmp_path / "photos"


def test_card_is_cut_out_upright(photos):
    card = photo_preparation.crop_card(cv.imread(str(photos / "e6.jpg")))
    height, width = card.shape[:2]
    assert height == photo_preparation.CARD_HEIGHT
    assert 0.5 < width / height < 0.6  # the proportions of a playing card
    assert card[0, 0].sum() == 0  # rounded corners are masked out


def test_dataset_structure(photos, tmp_path):
    out = dataset.generate_dataset(
        DATA_DIR / "test_backgrounds",
        photos,
        tmp_path / "dataset",
        20,
        1,
        seed=1,
        backgrounds="all",
    )
    for split, count in [("train", 16), ("val", 3), ("test", 1)]:
        assert len(list((out / split / "images").glob("*.jpg"))) == count
        assert len(list((out / split / "labels").glob("*.txt"))) == count
    assert "0: e6" in (out / "data.yaml").read_text()


def test_images_and_labels(photos, tmp_path):
    augment = dataset.Augmentations(overlap=False)  # every card is fully visible
    out = dataset.generate_dataset(
        DATA_DIR / "test_backgrounds",
        photos,
        tmp_path / "dataset",
        20,
        1,
        augment,
        seed=1,
        backgrounds="all",
    )
    image = cv.imread(str(out / "train" / "images" / "0.jpg"))
    assert image.shape == (dataset.IMAGE_SIZE, dataset.IMAGE_SIZE, 3)
    for label_file in out.glob("*/labels/*.txt"):
        class_id, *box = label_file.read_text().split()
        assert class_id == "0"
        assert all(0 <= float(value) <= 1 for value in box)
