# Bridge AI Project

**Research prototype:** Explainable AI-Based Bridge Defect Severity Assessment and Risk-Based Maintenance Prioritization.

This repository implements multi-label bridge-image segmentation, pixel-domain defect measurements, explainable visual concern summaries, a provisional inspection review queue, and a Streamlit dashboard. **It does not issue certified structural condition ratings, repair orders, or maintenance deadlines.** Formal engineering maintenance priority is `NOT_ASSESSED` in the production reference policy; a separately labelled research simulation is not an engineering decision.

## Implementation status

| Stage | Repository evidence |
| --- | --- |
| 0 — Dataset audit | `src/data/dataset_audit.py`, dataset reports |
| 1 — Segmentation | `src/segmentation/`, `configs/`, training/evaluation scripts |
| 2 — Pixel-domain measurements | `src/measurement/`, `tests/test_defect_measurement.py` |
| 3 — Explainable visual severity | `src/measurement/severity.py`, `tests/test_explainable_severity.py` |
| 4 — Inspection review prioritization / engineering abstention | `src/prioritization/`, `tests/test_maintenance_prioritization.py` |
| 5 — Interactive dashboard | `app.py`, `src/dashboard/`, `tests/test_dashboard.py` |
| 6–8 — Qualitative analysis, sensitivity, model comparisons | `reports/`, `scripts/`, experiment configurations |

**Status means code and supporting reports exist, not that an independent third party has reproduced all reported results.**

## Dataset and usage constraints

- Dataset: DACL10K-v2 development phase, version 20230811; 19 independent segmentation classes.
- Images: 6,935 train, 975 development-validation, 1,012 testdev (testdev annotations unavailable in this dataset package).
- Dataset licensing: **CC BY-NC 4.0**. Obtain the dataset from its authorized source and comply with attribution and noncommercial restrictions. This repository does not grant rights to the dataset or its images.
- The dataset does **not** provide certified severity, structural risk, or maintenance-priority ground truth.
- Physical crack width, length and damage depth **cannot** be inferred in millimetres from an uncalibrated image; the implemented image measurements are pixel-domain observations.

## Environment

Use Python **3.11** with compatible PyTorch and torchvision packages.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dashboard.txt
```

Dependencies are specified with minimum versions rather than an exact locked environment. Record the Python, PyTorch, CUDA/CPU, and package versions used in any reproduction.

## Dataset configuration

Download DACL10K-v2 separately, then update `dataset.root_dir` in the YAML configuration you run. Some historical configs contain the original author's **local macOS, Colab, or Kaggle paths**; these are examples, not portable defaults.

Expected structure:

```text
dacl10k_v2_devphase/
  images/train/
  images/validation/
  images/testdev/
  annotations/train/
  annotations/validation/
```

For the initial dataset audit:

```bash
python src/data/dataset_audit.py --config configs/dataset.yaml
```

## Reproducing reported segmentation evaluation

The reported frozen Experiment 02 model is configured in `configs/exp_02_sqrt_weighted_bcedice.yaml`. Its checkpoint is **not distributed in this Git repository** (`*.pth` is gitignored). A reviewer must obtain the exact trained checkpoint separately from the authors or rerun the documented training pipeline using the required baseline initialization checkpoint and licensed dataset. No public checkpoint download URL is currently documented.

Once you have the correct checkpoint and dataset:

```bash
python scripts/evaluate_checkpoints.py \
  --checkpoint /path/to/exp02/best_model.pth \
  --root-dir /path/to/dacl10k_v2_devphase \
  --output-dir reports/checkpoint_eval/exp02 \
  --threshold 0.5 \
  --batch-size 8 \
  --device cpu
```

This script evaluates the full 975-image development-validation split unless `--max-samples` is explicitly provided. The metric is the arithmetic mean of 19 per-class IoUs. **The development-validation set was reused for historical experiment selection; results are not independent held-out test performance.**

The project reports a baseline 33.84% macro mIoU, Experiment 02 35.42%, and Experiment 04 35.08% on the development-validation split; four-view test-time augmentation on frozen Experiment 02 was reported separately at 36.80%. These are **reported research results, not independently rerun or verified by this README update**. See `reports/model_improvement/` for comparability caveats. Experiment 05 is a separate 640×640 crop-based investigation and must not be treated as directly controlled evidence of cropping alone.

## Dashboard

```bash
python3.11 -m streamlit run app.py
```

- **Saved-Results Demonstration**: view bundled previously generated outputs without a model checkpoint. Saved results are not new inference.
- **End-to-End Live Inference**: supply a valid trained checkpoint. A missing or invalid checkpoint now produces an error rather than a misleading zero-defect result.
- **Engineering context**: example inputs are illustrative; PE/SE verification is unchecked by default and requires deliberate confirmation. The production policy abstains from certified maintenance decisions.

## Tests

```bash
python3.11 -m unittest discover -s tests -v
```

Some tests depend on locally available checkpoints, dataset files or bundled demonstration fixtures and may skip when those are absent. Run and record the test output in the target environment; a passing historical report is not evidence of a fresh CI run.

## Research integrity and limitations

1. Segmentation output is not an engineering safety assessment.
2. Optical model confidence is not calibrated structural risk.
3. The provisional review queue is a human-inspection aid; the production maintenance decision remains `NOT_ASSESSED`.
4. Development-validation reuse, absent independent engineer assessment, class imbalance, and the lack of publicly downloadable frozen checkpoints limit generalization and third-party reproducibility.
5. Reviewers should inspect `reports/` and the associated manuscript for the exact experiment protocol, negative results, qualitative failures, and sensitivity analysis.

## Repository code and dataset licensing

Dataset license: CC BY-NC 4.0 (see the dataset's own terms). A separate repository-wide source-code license has not been confirmed; **do not assume the dataset license automatically licenses the code**.
