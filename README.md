# SHEL - Jass card detection and score keeping

[![CI](https://github.com/Moikii/SHEL/actions/workflows/ci.yml/badge.svg)](https://github.com/Moikii/SHEL/actions/workflows/ci.yml)
[![Website](https://github.com/Moikii/SHEL/actions/workflows/pages.yml/badge.svg)](https://moikii.github.io/SHEL/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)

**SHEL** (named after the four suits *Schelle, Herz, Eichel, Laub*) recognizes the playing cards
of [Jass](https://en.wikipedia.org/wiki/Jass), as it is played in Vorarlberg (Austria), through a
camera and keeps the score automatically.

There is no public dataset for these cards, so instead of labelling thousands of photos by hand,
SHEL **generates its own labelled training data** from a single photo per card. The trained model
runs **directly in the browser**, on a laptop or a phone.

### ▶️ [Try it in your browser](https://moikii.github.io/SHEL/)

No cards at hand? The page has example images, and you can upload photos.

![The web app detecting cards and keeping the score](docs/images/web_app.png)

## Highlights

- **Synthetic training data:** 36 photos of the cards are turned into an unlimited number of
  labelled images: cards are cut out, then pasted onto texture backgrounds with random size,
  rotation, overlap, lighting and camera effects.
- **Experiments:** which of these variations actually matter? Every training set leaves one out,
  and all models are compared on one shared, realistic test set and on real photos. Rotation
  turned out to matter most, and a model's own test set hides such gaps: trained without any
  variation, a model scores 1.000 there, but 0.07 on the realistic test set.
- **Runs in the browser:** the YOLO model is exported to ONNX and runs on the visitor's device
  with ONNX Runtime Web (on the GPU via WebGPU where available). No server, so it is hosted for
  free on GitHub Pages, and camera images never leave the device.
- **Live score keeping:** decides who wins each trick, adds up the points per player or team and
  announces the winner.
- **Reproducible:** one command line tool for the whole pipeline, one script that reproduces all
  experiments, tests and CI.

## How it works

```mermaid
flowchart LR
    A[36 card photos] -->|find the card,<br/>straighten it| B[cut-out cards]
    T[texture backgrounds<br/>DTD] --> C
    B -->|size, rotation, overlap,<br/>lighting, camera effects| C[synthetic images<br/>+ YOLO labels]
    C -->|fine-tune<br/>YOLOv8n| D[card detector]
    D -->|export| W[ONNX model<br/>in the browser]
    E[camera] --> W
    W -->|cards stable for<br/>n frames| F[Jass rules]
    F --> G[scoreboard]
```

### 1. From photos to training data

![A photo, the cut-out card and a generated training image](docs/images/pipeline.jpg)

Each card was photographed once on a table ([`data/photos`](data/photos)). The card is found by
its colour (it is brighter and less saturated than the table) or by its edges, and cut out of the
photo with a perspective warp, so it ends up upright and rectangular
([`photo_preparation.py`](src/shel/photo_preparation.py)).

[`dataset.py`](src/shel/dataset.py) then composes 640×640 images: a random texture from the
[Describing Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) as background, and 1 to
6 cards with random size and position. Four kinds of variation can be switched on and off:

| Variation | What it does |
|---|---|
| overlap | cards may lie on top of each other and stick out of the image |
| rotation | cards are rotated by any angle (otherwise they stay upright) |
| lighting | random brightness and contrast per card, uneven light, soft shadows and a colour cast |
| camera | slight perspective tilt per card, blur, sensor noise and JPEG artefacts |

The labels are computed from the *visible* part of each card: cards that are mostly covered get no
label, and boxes only cover what can be seen. The approach follows
[this paper on synthetic playing card datasets](https://arxiv.org/abs/2109.11861).

### 2. Training

A pre-trained YOLOv8n, the smallest YOLO model and fast enough for live detection in a browser,
is fine-tuned with [Ultralytics](https://github.com/ultralytics/ultralytics)
([`training.py`](src/shel/training.py)). The model on the website was trained on 40,000 images
for 20 epochs, with an input size of 416 pixels (12 minutes on an RTX 5070 Ti); see the
experiments below for why.

### 3. In the browser

The trained model is exported to ONNX and runs with
[ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
([`web/detector.js`](web/detector.js)). Since every card exists only once in the deck, only the
most confident box per card is kept. A card only counts as played once it was detected in several
consecutive frames, and every card counts only once per game, so cards of earlier tricks can stay
on the table. When every player has played a card, the rules ([`web/jass.js`](web/jass.js))
decide who wins the trick and how many points it is worth; the winner leads the next trick.

## Experiments

**Question:** which variations in the synthetic training data actually matter? Every training
set below has 10,000 images, with one kind of variation switched off. All models are YOLOv8n,
trained for 20 epochs.

**Evaluation:** each dataset has its own test split, but that only shows how well a model handles
*the kind of images it was trained on*. So all models are also compared on one **shared,
realistic test set**: 1,000 images with all variations switched on, on background textures that
none of the training sets contains (every seventh texture category of the DTD is held out). The
third measure is the **36 real photos** of the cards on a table.

| Training data | Own test set mAP50-95 | Realistic test set mAP50-95 | Precision | Recall | Real photos correct |
|---|---:|---:|---:|---:|---:|
| all variations | 0.978 | **0.973** | 0.975 | 0.962 | 36/36 |
| without overlap | 0.998 | **0.872** | 0.960 | 0.882 | 36/36 |
| without rotation | 0.992 | **0.159** | 0.438 | 0.168 | 36/36 |
| without lighting | 0.980 | **0.813** | 0.815 | 0.750 | 36/36 |
| without camera effects | 0.980 | **0.916** | 0.920 | 0.855 | 34/36 |
| no variation at all | 1.000 | **0.071** | 0.150 | 0.154 | 34/36 |
| all variations, 2,500 images | 0.935 | **0.940** | 0.942 | 0.903 | 36/36 |
| all variations, 40,000 images | 0.985 | **0.985** | 0.988 | 0.975 | 36/36 |

![Own vs. realistic test set](docs/images/experiments_test_sets.png)

- **The own test set is misleading.** The model trained without any variation scores a perfect
  1.000 on its own test set, but only 0.071 on the realistic one: it learned to recognize upright,
  evenly lit cards on clean backgrounds, and nothing else.
- **Rotation matters by far the most** (0.159 without it), followed by lighting (0.813), overlap
  (0.872) and camera effects (0.916). Every variation helps; all together reach 0.973.
- **More data helps, with diminishing returns:** 2,500 → 10,000 → 40,000 images give 0.940 →
  0.973 → 0.985.
- **The real photos are too easy to tell the models apart:** each shows a single, almost upright
  card, and the cards were cut out of these very photos. Even the model trained without rotation
  recognizes all 36. A test set of real game situations, labelled by hand, would be the next step.

![Learning curves](docs/images/experiments_learning_curves.png)

The learning curves (on each run's own validation set) show the same trap: all models look
almost equally good during training. With 10,000 images most of the progress happens in the
first 10 epochs (0.960 after 10, 0.973 after 20); with 40,000 images, two epochs are already
better than 2,500 images after 20.

**Training settings for the final model.** Starting from the best variations (all of them), a
few training settings were compared on the realistic test set:

| Training settings (all variations, 10,000 images unless noted) | Training time | Realistic test set mAP50-95 | Precision | Recall | Real photos correct |
|---|---:|---:|---:|---:|---:|
| YOLOv8n, 20 epochs, 640 px (reference) | 5 min | **0.973** | 0.975 | 0.962 | 36/36 |
| 10 epochs | 3 min | **0.961** | 0.972 | 0.932 | 36/36 |
| 40 epochs | 10 min | **0.980** | 0.981 | 0.971 | 36/36 |
| YOLO11n instead of YOLOv8n | 5 min | **0.974** | 0.979 | 0.954 | 36/36 |
| 416 px input instead of 640 | 3 min | **0.959** | 0.964 | 0.946 | 35/36 |
| 40,000 images, 640 px | 20 min | **0.985** | 0.988 | 0.975 | 36/36 |
| 40,000 images, 416 px input (used on the website) | 12 min | **0.977** | 0.973 | 0.975 | 36/36 |

Twice the epochs bring only a little, and the newer YOLO11n is no better than YOLOv8n here. A
smaller input size of 416 instead of 640 pixels costs some accuracy, but the model runs 2.3 times
faster in the browser on the CPU (about 90 instead of 210 ms per image in Firefox, without
WebGPU), which matters for live detection on phones. The website therefore uses
**40,000 images at 416 px**: 0.977 instead of 0.985 at 640 px, at 2.3 times the speed. All results are in
[`experiments/results`](experiments/results), and the script that produces them is
[`experiments/run_experiments.py`](experiments/run_experiments.py).

## Run it yourself

### The website

The website is static, so any web server works. It needs the exported model in `web/model`:
either download it from the [latest release](https://github.com/Moikii/SHEL/releases/latest) or
train your own (see below).

```bash
gh release download --repo Moikii/SHEL --pattern shel.onnx --pattern shel.json --dir web/model
python -m http.server --directory web
```

Then open <http://localhost:8000>. Browsers only allow camera access on `localhost` or over HTTPS,
so to use a phone, open the [hosted version](https://moikii.github.io/SHEL/).

### Train your own model

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (on Linux or Windows;
on Apple Silicon Macs training runs on `--device mps`, but slowly).

```bash
git clone https://github.com/Moikii/SHEL.git && cd SHEL
uv sync --extra train

# 1. generate training data (the texture backgrounds, 625 MB, are downloaded on first use)
uv run shel generate-dataset --photos data/photos --output datasets/cards --images 10000

# 2. fine-tune YOLOv8n
uv run shel train --data datasets/cards --name cards

# 3. evaluate on the test split and on the real photos
uv run shel evaluate runs/cards/weights/best.pt --data datasets/cards --photos data/photos

# 4. export it for the website (writes web/model/shel.onnx and shel.json)
uv run shel export runs/cards/weights/best.pt
```

`uv run shel <command> --help` lists all options, e.g. `--no-overlap` or `--no-lighting` for
`generate-dataset`. For a different deck, or any other kind of object, put one photo per class
into a folder, named after the class (e.g. `hu.jpg` for the Herz Unter).

To reproduce all experiments of this README (about 1.5 hours on an RTX 5070 Ti; finished
steps are skipped, so it can be interrupted):

```bash
uv run python experiments/run_experiments.py
```

## Project structure

```
data/photos/                 # one photo per card, the input of everything
src/shel/
├── photo_preparation.py     # find the card in a photo and cut it out
├── dataset.py               # synthetic dataset generation (YOLO format)
├── training.py              # training, evaluation and ONNX export (wraps Ultralytics)
├── downloads.py             # download of the texture backgrounds
└── cli.py                   # `shel` command line tool
experiments/                 # script and results of the experiments
web/                         # the website: detection, Jass rules and score keeping
tests/                       # Python tests (web/jass.test.js for the JavaScript)
docs/course/                 # the original course submissions and final report
```

## Development

```bash
uv sync                          # without the training dependencies
uv run pytest
uv run ruff check . && uv run ruff format --check .
node --test "web/*.test.js"      # tests of the Jass rules and the score keeping
```

GitHub Actions runs all of these on every push ([`ci.yml`](.github/workflows/ci.yml)) and
publishes the website with the model of the latest release on every push to `main` and every
new release ([`pages.yml`](.github/workflows/pages.yml)).

## Limitations and ideas

- The model only knows this deck (Piatnik's single German cards), and the training images are
  synthetic. Real lighting and camera angles that are very different from them can still cause
  mistakes.
- The real photos used for testing are the same photos the cards were cut out of; a test set of
  real game situations, labelled by hand, would be a stronger test.
- The camera only sees the table, so Weis and Stöck have to be entered by hand. Cards have to be
  played in order, and the app trusts that the game is played legally.
- Ideas: use the game rules to correct impossible detections (e.g. a card seen twice), and
  recognize which player played a card from its position on the table.

## Background

SHEL started in 2023 as the project for the course *Applied Deep Learning* at TU Wien. The
original submissions and the final report are in [`docs/course`](docs/course), together with
[what changed since then](docs/course/README.md#what-changed-since-then): the app moved from
Streamlit into the browser, training from Google Colab to a local GPU, and the experiments got a
shared, realistic test set. The [demo video](https://www.youtube.com/watch?v=WZPn0D6OPzg) shows the
original version.

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
[OpenCV](https://opencv.org/) and [ONNX Runtime Web](https://onnxruntime.ai/). Backgrounds from the
[Describing Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) (Cimpoi et al., 2014),
which is provided for research purposes. The card designs belong to
[Piatnik](https://www.piatnik.com/); the photos in [`data/photos`](data/photos) are only included
to reproduce the training data.
