"""
SHEL command line interface.

The whole pipeline, from card photos to the model in the web app:

    shel generate-dataset --photos data/photos --output datasets/my_data
    shel train --data datasets/my_data --name my_model
    shel evaluate runs/my_model/weights/best.pt --data datasets/my_data --photos data/photos
    shel export runs/my_model/weights/best.pt
"""

import argparse
import logging
import sys
from pathlib import Path


def _generate_dataset(args: argparse.Namespace) -> int:
    from shel.dataset import SPLITS, Augmentations, generate_dataset
    from shel.downloads import get_backgrounds_dir

    augment = Augmentations(
        overlap=not args.no_overlap,
        rotation=not args.no_rotation,
        lighting=not args.no_lighting,
        camera=not args.no_camera,
        min_size=args.min_size,
        max_size=args.max_size,
    )
    if args.backgrounds:  # own backgrounds: use all of them
        backgrounds_dir, part = args.backgrounds, "all"
    else:  # DTD: some texture categories are reserved for the realistic test set
        backgrounds_dir, part = get_backgrounds_dir(), "test" if args.test_set else "train"
    output = generate_dataset(
        backgrounds_dir=backgrounds_dir,
        photos_dir=args.photos,
        output_dir=args.output,
        number_of_images=args.images,
        max_number_of_cards_per_image=args.max_cards,
        augment=augment,
        seed=args.seed,
        backgrounds=part,
        splits={"test": 1.0} if args.test_set else SPLITS,
    )
    print(f"Dataset written to {output}")
    return 0


def _train(args: argparse.Namespace) -> int:
    from shel.training import train

    run_dir = train(
        dataset=args.data,
        base_model=args.model,
        epochs=args.epochs,
        image_size=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
    )
    weights = run_dir / "weights" / "best.pt"
    print(f"\nTraining finished. Best weights: {weights}")
    print(f"Export them for the web app with: shel export {weights}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from shel import training

    if not args.data and not args.photos:
        print("Nothing to do: pass --data and/or --photos", file=sys.stderr)
        return 2
    if args.data:
        metrics, output = training.validate(args.weights, args.data, args.split, args.device)
        values = ", ".join(f"{key} {value:.3f}" for key, value in metrics.items())
        print(f"\n{args.split} split of {args.data}: {values}")
        print(f"Confusion matrix and plots: {output}")
    if args.photos:
        results = training.evaluate_photos(args.weights, args.photos, args.device)
        correct = sum(result.correct for result in results)
        print(f"\nReal photos: {correct} of {len(results)} recognized correctly")
        for result in results:
            if not result.correct:
                print(f"  {result.card}: detected {result.predicted or 'nothing'}")
    return 0


def _export(args: argparse.Namespace) -> int:
    from shel.training import export_onnx

    print(f"Model exported to {export_onnx(args.weights, args.output)}")
    return 0


def _download_backgrounds(_: argparse.Namespace) -> int:
    from shel.downloads import get_backgrounds_dir

    print(get_backgrounds_dir())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    defaults = argparse.ArgumentDefaultsHelpFormatter

    gen = commands.add_parser(
        "generate-dataset", help="generate a synthetic YOLO dataset", formatter_class=defaults
    )
    gen.add_argument(
        "--photos", type=Path, required=True, help="folder with one photo per card, e.g. hu.jpg"
    )
    gen.add_argument("--output", type=Path, required=True, help="output folder")
    gen.add_argument(
        "--backgrounds",
        type=Path,
        help="folder of background images (default: the Describing Textures Dataset, "
        "downloaded automatically)",
    )
    gen.add_argument("--images", type=int, default=10_000, help="number of images")
    gen.add_argument("--max-cards", type=int, default=6, help="max. cards per image")
    gen.add_argument("--min-size", type=float, default=0.1, help="min. card height (of image)")
    gen.add_argument("--max-size", type=float, default=0.7, help="max. card height (of image)")
    gen.add_argument("--no-overlap", action="store_true", help="cards do not overlap")
    gen.add_argument("--no-rotation", action="store_true", help="cards stay upright")
    gen.add_argument("--no-lighting", action="store_true", help="no lighting changes")
    gen.add_argument("--no-camera", action="store_true", help="no blur, noise or perspective")
    gen.add_argument(
        "--test-set",
        action="store_true",
        help="generate a test set only, with background textures the training sets don't use",
    )
    gen.add_argument("--seed", type=int, default=42)
    gen.set_defaults(func=_generate_dataset)

    train = commands.add_parser("train", help="fine-tune a YOLO model", formatter_class=defaults)
    train.add_argument("--data", type=Path, required=True, help="dataset folder or its data.yaml")
    train.add_argument("--model", default="yolov8n.pt", help="pre-trained model to start from")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch", type=int, default=16, help="batch size, -1 to fit GPU memory")
    train.add_argument("--imgsz", type=int, default=640, help="input image size")
    train.add_argument("--device", help="e.g. 0 for the first GPU or cpu (default: auto)")
    train.add_argument("--project", type=Path, default=Path("runs"), help="folder for all runs")
    train.add_argument("--name", help="name of this run (default: train)")
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=_train)

    evaluate = commands.add_parser(
        "evaluate",
        help="evaluate a trained model",
        description="Evaluate trained weights on a dataset split and/or on real photos that "
        "show one card each, named after the card.",
        formatter_class=defaults,
    )
    evaluate.add_argument("weights", type=Path, help="e.g. runs/my_model/weights/best.pt")
    evaluate.add_argument("--data", type=Path, help="dataset folder or its data.yaml")
    evaluate.add_argument("--split", default="test", choices=("train", "val", "test"))
    evaluate.add_argument("--photos", type=Path, help="folder of real photos, e.g. data/photos")
    evaluate.add_argument("--device", help="e.g. 0 for the first GPU or cpu (default: auto)")
    evaluate.set_defaults(func=_evaluate)

    export = commands.add_parser(
        "export", help="export a model for the web app (ONNX)", formatter_class=defaults
    )
    export.add_argument("weights", type=Path, help="e.g. runs/my_model/weights/best.pt")
    export.add_argument("--output", type=Path, default=Path("web/model"), help="output folder")
    export.set_defaults(func=_export)

    backgrounds = commands.add_parser(
        "download-backgrounds", help="download the Describing Textures Dataset (625 MB)"
    )
    backgrounds.set_defaults(func=_download_backgrounds)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
