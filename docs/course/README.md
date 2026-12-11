# Course submissions

SHEL started as the project for the course *Applied Deep Learning* (winter term 2023) at TU Wien,
which was split into three assignments. These documents are kept as they were submitted (only
links were updated), so they describe the original version of the project:

| Assignment | Task | Submission |
|---|---|---|
| 1 - Initiate | Choose a project, research related work, plan the work | [A1_Initiate.md](A1_Initiate.md), [references](references.md) |
| 2 - Hacking | Dataset generation, training pipeline, experiments, tests | [A2_Hacking.md](A2_Hacking.md) |
| 3 - Deliver | Demo application, final report, presentation | [A3_Deliver.md](A3_Deliver.md), [final report (PDF)](A3_Report.pdf) |

## What changed since then

- **Runs in the browser instead of a Streamlit app.** The original app needed a phone as IP
  webcam in the local network and could not be hosted (see A3). The model now runs directly in
  the browser with ONNX Runtime Web, so the demo is a static website on GitHub Pages that can use
  the camera of any laptop or phone.
- **Local training instead of Google Colab.** The Colab notebook (still available in the
  [repository history](https://github.com/Moikii/SHEL/blob/69e776a/src/pipeline.ipynb)) was
  replaced by the `shel` command line tool and a script that reproduces all experiments.
- **Better training data.** New photos of the cards, which are now cut out with a perspective
  correction. The generator adds lighting and camera effects, and cards that are mostly covered by
  other cards no longer get a label (A2 already suspected that this lowered the recall).
- **Fairer evaluation.** All models are compared on one shared, realistic test set with background
  textures that none of the training sets contains, and on real photos.
