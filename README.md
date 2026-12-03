# Bridge AI Project

Research implementation for **multi-label semantic bridge defect segmentation, pixel-domain defect measurements, explainable visual inspection review prioritization, and explicit abstention from formal engineering maintenance decisions**.

**Status:** Research prototype, not a certified structural safety assessment or automated repair-decision system. This README supersedes an outdated Stage 0-only status.

## Implemented research stages

- **Stage 0 — Dataset audit:** DACL10K-v2 development-phase inventory and class-imbalance checks.
- **Stage 1 — Segmentation:** DeepLabV3+ (ResNet34), 19 independent sigmoid output channels; baseline and Experiments 02–05 with training/evaluation scripts and experiment-specific YAML configurations.
- **Stage 2 — Defect measurements:** Pixel-area, connected components, bounding boxes and image-space geometry; **not calibrated millimetres**.
- **Stage 3 — Explainable visual severity:** Rule-based observation-level descriptions, optical uncertainty and review flags; **not certified structural condition ratings**.
- **Stage 4 — Inspection review queue:** Provisional ranking for human inspection; separate engineering maintenance output remains **NOT_ASSESSED** under production policy. Academic simulation mode is separately labelled.
- **Stage 5 — Streamlit dashboard:** Saved-results demonstration without GPU and optional live inference **requiring a valid trained checkpoint**.
- **Stage 6 — Qualitative evaluation and ranking sensitivity:** Scripts, figures and reports in `reports/`.
- **Stage 8 — Model-improvement experiments:** Comparison notes and configurations in `reports/model_improvement/`.

Implementation does **not** imply independent field validation, regulatory approval, or an untouched held-out test evaluation.

## Dataset

**DACL10K-v2** (development phase, version 20230811), 19 classes:
- 6,935 training images and annotations
- 975 development-validation images and annotations
- 1,012 testdev images without public annotations

The dataset is not redistributed here. Obtain it from its original provider and comply with its **CC BY-NC 4.0** terms. Configure local paths in `configs/*.yaml`; any absolute paths committed in historical experiment configs are environment-specific examples.

## Environment and quick start

Python **3.11** is recommended for the Streamlit environment. Install a platform-compatible PyTorch/Torchvision pair before the remaining packages where needed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dashboard.txt
```

**Saved-results demo** (no checkpoint needed, but demo assets must exist):

```bash
python -m streamlit run app.py
```

**Live model inference** requires a separately supplied trained checkpoint. If the checkpoint is missing, corrupt or fails to load, the pipeline raises an error rather than returning a misleading clean scan. Example:

```bash
python -m src.segmentation.predict --image /path/to/inspection.jpg \
  --checkpoint /path/to/verified_exp02_best_model.pth \
  --output-dir outputs/predictions
```

The dashboard's live mode likewise requires a checkpoint path. Its saved-results mode is for demonstrations only.

## Evaluation and reproducibility

The repository contains code and reports, **not the trained `.pth` checkpoint files** (`.gitignore` excludes them). To reproduce reported metrics, you must obtain the exact checkpoint from the authors and the licensed DACL10K-v2 dataset, then verify checkpoint identity and matching configuration. **No public checkpoint download or cryptographic SHA-256 checksum is supplied in this repository as of this update.** Do not treat a random local `best_model.pth` as the published checkpoint.

For the full 975-image **development-validation** split, run:

```bash
python scripts/evaluate_checkpoints.py \
  --checkpoint /path/to/verified_exp02_best_model.pth \
  --root-dir /path/to/dacl10k_v2_devphase \
  --output-dir reports/checkpoint_eval/exp02 \
  --threshold 0.5 --device auto
```

The evaluator writes `eval_report.json` and `per_class_table.csv`. For the corresponding Experiment 02 configuration, see `configs/exp_02_sqrt_weighted_bcedice.yaml`. For full experiment comparability and limitations, see `reports/model_improvement/`.

**Previously reported development-validation results (not independently rerun in this README update):**

| Variant | Macro mIoU | Qualification |
| --- | ---: | --- |
| Stage 1 baseline | 33.84% | 512×512 development-validation |
| Exp 02 class-weighted fine-tuning | 35.42% | Frozen best checkpoint; 512×512 development-validation |
| Exp 04 unweighted continuation control | 35.08% | 512×512 development-validation |
| Exp 02 four-view flip TTA | 36.80% | Inference-time variant on reused development-validation |

The same 975-image validation split was used repeatedly for model development; **these results are not independent held-out test estimates**. Exp 05's final reported result requires separate artifact/checkpoint verification before being advertised as reproducible. A 640×640 evaluation is not directly controlled against 512×512 runs.

Run repository tests (dependencies and available demo fixtures required):

```bash
python -m unittest discover -s tests -v
```

Some tests may skip when licensed dataset or private checkpoints are unavailable. This README update does **not** claim a new full test-suite pass.

## Research safeguards

- Geometry is in **pixels or image-area percentages**, not physical dimensions without calibration.
- The inspection review queue is **not** a statutory maintenance or repair priority.
- Production engineering maintenance output remains **`NOT_ASSESSED`**.
- Research simulation mode must not be interpreted as certified professional assessment.
- Dashboard PE/SE verification is **off by default**; user-entered text alone is not independent verification.
- The system must **fail closed** on missing or invalid live-inference checkpoints.

## Repository layout

- `src/data/` — dataset and audit utilities
- `src/segmentation/` — training, inference and evaluation
- `src/measurement/` — defect geometry and explainable visual severity
- `src/prioritization/` — review queue and engineering abstention policies
- `src/dashboard/`, `app.py` — Streamlit interface
- `configs/` — training and dataset configurations
- `scripts/` — evaluation, dashboard launch and experiment helpers
- `tests/` — automated regression tests
- `reports/` — research outputs and limitations
- `demo_data/` — demonstration fixtures

## Licensing and citation

The **DACL10K-v2 dataset** has its own CC BY-NC 4.0 license. That is **not** a declaration that all repository code is CC BY-NC 4.0; no separate repository-wide code license is provided here. Obtain permission before reusing code beyond rights granted by applicable law or a later repository license. Cite the DACL10K dataset publication and relevant original model/tool authors as applicable.

**Repository:** https://github.com/edkundan/bridge-ai-project

For publication, record a specific Git commit SHA and disclose checkpoint/data availability, evaluation split reuse, and lack of independent field validation.
