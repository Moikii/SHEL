"""
Train, evaluate and export YOLO models.

Needs the ``train`` extra (``uv sync --extra train``). Ultralytics writes every training run to its
own folder (``runs/<name>/``) containing ``results.csv`` with the metrics of each epoch and the
weights in ``weights/best.pt``.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from shel import downloads, photo_preparation

DEFAULT_BASE_MODEL = "yolov8n.pt"  # small and fast enough to run live in a browser
METRICS = ("precision", "recall", "mAP50", "mAP50-95")


def _base_model_path(base_model: str) -> str:
    """Ultralytics downloads pre-trained models into the current folder; use the cache instead."""
    path = Path(base_model)
    if path.parent != Path() or path.is_file():
        return base_model  # a path, or a model in the current folder
    weights = downloads.cache_dir() / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    return str(weights / path.name)


# column names in ultralytics' results.csv (older versions pad them with spaces)
_RESULT_COLUMNS = {
    "epoch": "epoch",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
}


def data_yaml(dataset: str | Path) -> Path:
    """Accept either a dataset folder or its ``data.yaml``."""
    path = Path(dataset)
    path = path / "data.yaml" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(f"No dataset description found at {path}")
    return path


def train(
    dataset: str | Path,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 20,
    image_size: int = 640,
    batch: int = 16,
    device: str | None = None,
    project: str | Path = "runs",
    name: str | None = None,
    seed: int = 42,
) -> Path:
    """
    Fine-tune a YOLO model on the dataset.

    ``device`` is passed to ultralytics, e.g. ``"0"`` for the first GPU or ``"cpu"``; by default
    a GPU is used if available. Returns the folder of the training run.
    """
    from ultralytics import YOLO

    model = YOLO(_base_model_path(base_model))
    model.train(
        data=str(data_yaml(dataset)),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=device,
        # absolute, otherwise ultralytics nests relative paths in its own runs directory
        project=str(Path(project).resolve()),
        name=name,
        exist_ok=True,
        seed=seed,
        deterministic=True,
        plots=True,
    )
    return Path(model.trainer.save_dir)


def load_results(run_dir: str | Path):  # -> pandas.DataFrame
    """Return the metrics per epoch of a training run (columns: epoch and :data:`METRICS`)."""
    import pandas as pd

    results = pd.read_csv(Path(run_dir) / "results.csv")
    results.columns = [column.strip() for column in results.columns]
    missing = set(_RESULT_COLUMNS) - set(results.columns)
    if missing:
        raise ValueError(f"{run_dir}/results.csv lacks the columns {', '.join(sorted(missing))}")
    return results[list(_RESULT_COLUMNS)].rename(columns=_RESULT_COLUMNS)


def validate(
    weights: str | Path,
    dataset: str | Path,
    split: str = "test",
    device: str | None = None,
    project: str | Path = "runs/validation",
    name: str | None = None,
) -> tuple[dict[str, float], Path]:
    """
    Evaluate trained weights on a dataset split.

    Returns the metrics and the output folder, which also contains the confusion matrix.
    """
    from ultralytics import YOLO

    metrics = YOLO(weights).val(
        data=str(data_yaml(dataset)),
        split=split,
        device=device,
        project=str(Path(project).resolve()),
        name=name or split,
        exist_ok=True,
        verbose=False,
    )
    box = metrics.box
    values = {"precision": box.mp, "recall": box.mr, "mAP50": box.map50, "mAP50-95": box.map}
    return {key: float(value) for key, value in values.items()}, Path(metrics.save_dir)


@dataclass(frozen=True)
class PhotoResult:
    card: str
    predicted: str | None  # most confident detection, None if nothing was found
    confidence: float
    iou: float  # overlap of that detection with the true position of the card

    @property
    def correct(self) -> bool:
        return self.predicted == self.card and self.iou >= 0.5


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_photos(
    weights: str | Path, photos_dir: str | Path, device: str | None = None
) -> list[PhotoResult]:
    """
    Run the model on real photos that show one card each, named after the card.

    The true position of the card is found the same way as for cutting it out (see
    :mod:`shel.photo_preparation`). A photo counts as correct if the most confident detection
    has the right class and overlaps the card (IoU >= 0.5).
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    results = []
    for path in photo_preparation.list_images(photos_dir):
        photo = cv.imread(str(path))
        corners = photo_preparation.find_card_corners(photo)
        truth = np.concatenate([corners.min(axis=0), corners.max(axis=0)])
        boxes = model(photo, conf=0.25, device=device, verbose=False)[0].boxes
        if len(boxes) == 0:
            results.append(PhotoResult(path.stem, None, 0.0, 0.0))
            continue
        best = int(boxes.conf.argmax())
        results.append(
            PhotoResult(
                card=path.stem,
                predicted=model.names[int(boxes.cls[best])],
                confidence=float(boxes.conf[best]),
                iou=_iou(boxes.xyxy[best].cpu().numpy(), truth),
            )
        )
    return results


def export_onnx(weights: str | Path, output_dir: str | Path) -> Path:
    """
    Export trained weights for the web app: ``shel.onnx`` and ``shel.json`` (class names).

    Returns the path of the ONNX model.
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    image_size = int(model.ckpt.get("train_args", {}).get("imgsz", 640))
    exported = Path(model.export(format="onnx", imgsz=image_size, simplify=True, opset=17))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "shel.onnx"
    exported.replace(target)
    names = [model.names[index] for index in sorted(model.names)]
    (output_dir / "shel.json").write_text(json.dumps({"imgsz": image_size, "names": names}) + "\n")
    return target
