"""
Reproduce the experiments of the README: how do overlap, rotation, lighting, camera effects and
the dataset size of the synthetic training data affect the trained model?

Every training set switches off one kind of variation. All models are then evaluated on

* their own test split (same kind of images as they were trained on),
* one shared *realistic* test set with all variations switched on and background textures that
  none of the training sets contains, and
* the 36 real photos of the cards on a table (``data/photos``).

Usage (needs an NVIDIA GPU, takes about 1.5 hours on an RTX 5070 Ti)::

    uv sync --extra train
    uv run python experiments/run_experiments.py

Finished steps are skipped, so the script can be interrupted and restarted. It writes
``experiments/results/*.json``, ``experiments/results.md`` and the figures in ``docs/images``.
"""

import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from shel import training
from shel.dataset import Augmentations, generate_dataset
from shel.downloads import get_backgrounds_dir

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "data" / "photos"
DATASETS = ROOT / "datasets" / "experiments"
RUNS = ROOT / "runs" / "experiments"
RESULTS = ROOT / "experiments" / "results"
FIGURES = ROOT / "docs" / "images"

EPOCHS = 20
IMAGES = 10_000
TEST_IMAGES = 1_000
SEED = 42

ALL = Augmentations()
# name: (augmentations, number of images)
EXPERIMENTS: dict[str, tuple[Augmentations, int]] = {
    "all": (ALL, IMAGES),
    "no_overlap": (Augmentations(overlap=False), IMAGES),
    "no_rotation": (Augmentations(rotation=False), IMAGES),
    "no_lighting": (Augmentations(lighting=False), IMAGES),
    "no_camera": (Augmentations(camera=False), IMAGES),
    "none": (Augmentations(overlap=False, rotation=False, lighting=False, camera=False), IMAGES),
    "all_2.5k": (ALL, 2_500),
    "all_40k": (ALL, 40_000),
}
# second round, on the dataset of "all": other training settings for the final model
# name: keyword arguments for training.train()
SETTINGS: dict[str, dict] = {
    "epochs_10": {"epochs": 10},
    "epochs_40": {"epochs": 40},
    "yolo11n": {"base_model": "yolo11n.pt"},
    "imgsz_416": {"image_size": 416},
    # candidate for the website: 416 px is 2.3x faster in the browser (on the CPU) than 640 px
    "final": {"dataset": "all_40k", "image_size": 416},
}
LABELS = {
    "all": "all variations",
    "no_overlap": "without overlap",
    "no_rotation": "without rotation",
    "no_lighting": "without lighting",
    "no_camera": "without camera effects",
    "none": "no variation at all",
    "all_2.5k": "all variations, 2,500 images",
    "all_40k": "all variations, 40,000 images",
    "epochs_10": "10 epochs",
    "epochs_40": "40 epochs",
    "yolo11n": "YOLO11n instead of YOLOv8n",
    "imgsz_416": "416 px input instead of 640",
    "final": "40,000 images, 416 px input (used on the website)",
}

log = logging.getLogger("experiments")


def dataset_ready(path: Path, number_of_images: int) -> bool:
    images = sum(1 for _ in path.glob("*/images/*.jpg")) if path.is_dir() else 0
    return (path / "data.yaml").is_file() and images == number_of_images


def make_dataset(path: Path, augment: Augmentations, number_of_images: int, **kwargs) -> Path:
    if dataset_ready(path, number_of_images):
        return path
    shutil.rmtree(path, ignore_errors=True)  # leftovers of an interrupted run
    log.info("Generating %s", path.name)
    return generate_dataset(
        get_backgrounds_dir(), PHOTOS, path, number_of_images, augment=augment, **kwargs
    )


def run(name: str, dataset: Path, test_set: Path, train_args: dict | None = None, **info) -> dict:
    result_file = RESULTS / f"{name}.json"
    if result_file.is_file():
        return json.loads(result_file.read_text())

    train_args = {"epochs": EPOCHS} | (train_args or {})
    weights = RUNS / name / "weights" / "best.pt"
    done = weights.is_file() and len(training.load_results(RUNS / name)) == train_args["epochs"]
    if not done:
        log.info("Training %s", name)
        training.train(dataset, project=RUNS, name=name, seed=SEED, **train_args)

    own, _ = training.validate(weights, dataset, project=RUNS / "validation", name=f"{name}-own")
    realistic, _ = training.validate(
        weights, test_set, project=RUNS / "validation", name=f"{name}-realistic"
    )
    photos = training.evaluate_photos(weights, PHOTOS)
    curves = training.load_results(RUNS / name)
    result = {
        "name": name,
        **info,
        "training": train_args,
        "own_test": own,
        "realistic_test": realistic,
        "photos_correct": sum(photo.correct for photo in photos),
        "photos_total": len(photos),
        "photos_wrong": [
            {"card": p.card, "predicted": p.predicted} for p in photos if not p.correct
        ],
        "curves": {column: curves[column].tolist() for column in curves.columns},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def training_minutes(name: str) -> float:
    with (RUNS / name / "results.csv").open() as file:
        header, *rows = [line.split(",") for line in file.read().split()]
    return float(rows[-1][[column.strip() for column in header].index("time")]) / 60


def markdown(results: list[dict]) -> str:
    """Two tables: the training data variations, and the training settings for the final model."""
    by_name = {r["name"]: r for r in results}

    def row(name: str, *first: str) -> str:
        r = by_name[name]
        real = r["realistic_test"]
        return (
            f"| {' | '.join(first)} | **{real['mAP50-95']:.3f}** | {real['precision']:.3f} "
            f"| {real['recall']:.3f} | {r['photos_correct']}/{r['photos_total']} |"
        )

    lines = [
        "| Training data | Own test set mAP50-95 | Realistic test set mAP50-95 | Precision "
        "| Recall | Real photos correct |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in EXPERIMENTS:
        lines.append(row(name, LABELS[name], f"{by_name[name]['own_test']['mAP50-95']:.3f}"))
    lines += [
        "",
        "| Training settings (all variations, 10,000 images unless noted) | Training time "
        "| Realistic test set "
        "mAP50-95 | Precision | Recall | Real photos correct |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ["all", *(name for name in SETTINGS if name != "final"), "all_40k", "final"]:
        label = {
            "all": "YOLOv8n, 20 epochs, 640 px (reference)",
            "all_40k": "40,000 images, 640 px",
        }.get(name, LABELS[name])
        lines.append(row(name, label, f"{training_minutes(name):.0f} min"))
    return "\n".join(lines) + "\n"


def plot(results: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    by_name = {r["name"]: r for r in results}
    factors = [name for name in EXPERIMENTS if not name.startswith("all_")]
    sizes = ["all_2.5k", "all", "all_40k"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. own vs. realistic test set for every training set
    names = list(EXPERIMENTS)[::-1]  # top to bottom in the order of the table
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = range(len(names))
    own = [by_name[n]["own_test"]["mAP50-95"] for n in names]
    real = [by_name[n]["realistic_test"]["mAP50-95"] for n in names]
    ax.barh(
        [i + 0.2 for i in y], own, 0.4, label="own test set (same kind of images)", color="#9db4d0"
    )
    ax.barh([i - 0.2 for i in y], real, 0.4, label="realistic test set (shared)", color="#b3261e")
    for i, value in zip(y, real, strict=True):
        ax.text(value + 0.01, i - 0.2, f"{value:.2f}", va="center", fontsize=8)
    ax.set_yticks(list(y), [LABELS[n] for n in names], fontsize=9)
    ax.set(xlabel="mAP50-95", xlim=(0, 1.08))
    ax.set_title("Every model looks good on its own test set - not on the realistic one")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "experiments_test_sets.png", dpi=120)
    plt.close(fig)

    # 2. learning curves (validation set of each run)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, group, title in ((axes[0], factors, "Variations"), (axes[1], sizes, "Dataset size")):
        for name in group:
            curves = by_name[name]["curves"]
            label = "all variations, 10,000 images" if group is sizes and name == "all" else None
            ax.plot(curves["epoch"], curves["mAP50-95"], label=label or LABELS[name])
        ax.set(xlabel="epoch", title=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("mAP50-95 on own validation set")
    fig.tight_layout()
    fig.savefig(FIGURES / "experiments_learning_curves.png", dpi=120)
    plt.close(fig)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    test_set = make_dataset(
        DATASETS / "realistic_test",
        ALL,
        TEST_IMAGES,
        seed=SEED + 1,  # different images than any training set
        backgrounds="test",  # held-out texture categories
        splits={"test": 1.0},
    )
    results = []
    for name, (augment, number_of_images) in EXPERIMENTS.items():
        dataset = make_dataset(DATASETS / name, augment, number_of_images, seed=SEED)
        info = {"images": number_of_images, "augmentations": asdict(augment)}
        results.append(run(name, dataset, test_set, **info))
    for name, settings in SETTINGS.items():
        train_args = dict(settings)
        dataset = train_args.pop("dataset", "all")
        info = {"images": EXPERIMENTS[dataset][1], "augmentations": asdict(ALL)}
        results.append(run(name, DATASETS / dataset, test_set, train_args, **info))
    (ROOT / "experiments" / "results.md").write_text(markdown(results))
    plot(results)
    print(markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
