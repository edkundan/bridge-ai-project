# Experiment 04 — Checkpoint Initialization & Colab Verification Report

**Status:** **`READY_FOR_EXP04`** *(Subject to Cell 4 `strict=True` model-weight compatibility check on Google Colab)*

---

## 1. Recovered Baseline Checkpoint & Experiment 02 Parity

- **Recovered Baseline Path (Google Drive):** `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth`
- **Verified Metadata:** `epoch = 15`, `best_miou = 0.3384`, `model_state_dict`, `optimizer_state_dict`, and `scheduler_state_dict` present (`scaler_state_dict` and `rng_states` absent).
- **Experiment 02 Initialization Confirmation:** `configs/exp_02_sqrt_weighted_bcedice.yaml` (Line 46) and `experiments/exp_02_sqrt_weighted_bcedice/checkpoints/best_model.pth` confirm that Experiment 02 initialized from this exact `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth` file with a **fresh** `AdamW` optimizer (`lr = 5e-5`) and **fresh** 5-epoch `CosineAnnealingLR` scheduler (`T_max = 5`).

---

## 2. Fresh Fine-Tuning Initialization vs. Resumption Contract

To ensure Experiment 04 initializes a **new 5-epoch run** rather than resuming the 15-epoch baseline:
- **Initial Launch (NO `--resume`):** `configs/exp_04_unweighted_continuation_control.yaml` sets `model.pretrained_checkpoint` to the recovered baseline `best_model.pth`. In `src/segmentation/train.py`, when `resume_path` is `None`, the trainer loads **only** `model_state_dict` (`strict=True`), ignores `optimizer_state_dict` / `scheduler_state_dict` / `epoch`, and starts at **`epoch = 1`** with a fresh `AdamW` (`lr = 5e-5`), fresh `CosineAnnealingLR` (`T_max = 5`), and `best_miou = 0.0`.
- **Disconnect Recovery (`--resume`):** Only if Colab disconnects mid-Exp 04, pass `--resume /content/drive/MyDrive/bridge_ai_experiments/exp_04_unweighted_continuation_control/checkpoints/latest_checkpoint.pth` to restore `epoch`, `model`, `optimizer`, `scheduler`, `scaler_state_dict`, and `rng_states`.

---

## 3. Matched Settings & Documented Differences vs. Experiment 02

| Setting | Experiment 02 | Experiment 04 | Match Status |
| :--- | :--- | :--- | :---: |
| Architecture / Encoder | `DeepLabV3Plus` / `resnet34` | `DeepLabV3Plus` / `resnet34` | Exact Match |
| Initialization | Drive Baseline Ep 15 (`0.3384`) | Drive Baseline Ep 15 (`0.3384`) | Exact Match |
| Sampling & Augmentation | Uniform (`shuffle=True`), standard aug | Uniform (`shuffle=True`), standard aug | Exact Match |
| Resolution & Batch Size | `512x512`, `batch_size=8`, `grad_accum=1` | `512x512`, `batch_size=8`, `grad_accum=1` | Exact Match |
| Optimizer / LR / Scheduler | `AdamW` (`5e-5`), WD `1e-4`, Cosine `5` epochs | `AdamW` (`5e-5`), WD `1e-4`, Cosine `5` epochs | Exact Match |
| Seed & Eval Protocol | Seed `42`, $\tau=0.50$, 19 classes | Seed `42`, $\tau=0.50$, 19 classes | Exact Match |
| **Loss Function (Treatment)** | `ClassWeightedBCEDiceLoss` | **`CombinedBCEDiceLoss` (unweighted)** | **Intended Treatment** |
| Precision | FP32 | FP16 AMP (`amp: true`; toggle `false` for FP32 parity) | Documented Difference |

---

## 4. Smoke Test & Resume Verification (Passed, Exit Status `0`)

Executed an isolated 2-epoch smoke test (`256x256`, `batch_size=4`, `--max-train-samples 8 --max-val-samples 4`) using a mock Epoch-15 baseline checkpoint (`epoch=15`, `best_miou=0.3384`, `optimizer_state_dict` at `lr=1e-4`, no `scaler_state_dict`/`rng_states`):
1. **Fresh Init (Epoch 1):** Started at `epoch = 1` (not 16), used fresh `lr = 5e-5` (not `1e-4`), left baseline checkpoint unmodified, and saved `scaler_state_dict` + `rng_states` to `latest_checkpoint.pth`.
2. **Resume (Epoch 2):** `--resume latest_checkpoint.pth` continued cleanly at `epoch = 2` (`len(history["train_loss"]) == 2`).
