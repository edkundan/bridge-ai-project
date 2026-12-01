# Stage 8 — Mandatory Preflight Audit Report

**Status:** **`READY_FOR_EXP04`** *(Subject to runtime model-weight compatibility verification of the recovered Google Drive Epoch 15 baseline checkpoint inside Colab; see `exp04_checkpoint_init_verification.md`).*

---

## 1. Task 1 — Checkpoint Verification

### 1.1 Local Checkpoint Inventory
Every `.pth` file in `experiments/` was inspected directly via `torch.load(..., map_location="cpu")`:

| Checkpoint Path | Epoch | Best Val mIoU | Optimizer / Scheduler | Pretrained Source in Config | Verdict |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `experiments/segmentation_baseline/checkpoints/best_model.pth` | `1` | `0.1656` | No | `None` (ImageNet init) | **Epoch 1 local smoke run only — NOT Epoch 15** |
| `experiments/segmentation_baseline/checkpoints/latest_checkpoint.pth` | `1` | `0.1656` | Yes | `None` | **Epoch 1 local smoke run only** |
| `experiments/segmentation_baseline/checkpoints_backup/best_model.pth` | `1` | `0.1656` | No | `None` | Identical backup of Epoch 1 |
| `experiments/exp_02_sqrt_weighted_bcedice/checkpoints/best_model.pth` | `5` | `0.3542` | No | `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth` | **Verified Exp 02** (resumed from Drive Epoch 15 baseline) |
| `experiments/pilot_run/checkpoints/best_model.pth` | `1` | `0.0211` | No | `None` | Pilot smoke run |
| `experiments/overfit_test/checkpoints/best_overfit_model.pth` | `18` | `None` | No | `None` | Overfit test |

### 1.2 Verification of Experiment 02 Initialization & Blocker Diagnosis
- **Exp 02 Provenance Confirmed:** `experiments/exp_02_sqrt_weighted_bcedice/checkpoints/best_model.pth` records `epoch=5`, `best_miou=0.3542`, and `config['model']['pretrained_checkpoint'] = '/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth'`.
- **Missing Epoch 15 Baseline Locally:** The actual 15-epoch baseline checkpoint (`33.84%` mIoU) resides only on Google Drive (`/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth`) and is not present anywhere on the local filesystem.
- **Explicit Blocker & Honest Alternative:** Per protocol, the local Epoch 1 checkpoint (`0.1656`) **must not** be substituted. Therefore, **Exp 04 is `BLOCKED`** until:
  1. Inside Google Colab, `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth` is verified to have `epoch == 15` and `best_miou == 0.3384`; **OR**
  2. If the Drive Epoch 15 checkpoint is unavailable/lost, Exp 04 is replaced with a **fresh 20-epoch unweighted baseline run from ImageNet weights** (`DeepLabV3+ ResNet34`, `encoder_weights="imagenet"`, 20 epochs, `CombinedBCEDiceLoss`) alongside a matched weighted comparator.

---

## 2. Task 3 — Data Leakage Audit

| Checkpoint | Training Data Used | Validation / Informative Usage | Leakage Governance Rule |
| :--- | :--- | :--- | :--- |
| **Stage 1 Baseline (15 ep)** | All `6,935` DACL10K-v2 `train` images | Evaluated on `975` `validation` images (`33.84%` mIoU) | `train` images are seen weights; **cannot** be treated as an independent holdout for this checkpoint. |
| **Experiment 02 (+5 ep)** | All `6,935` `train` images (init from Ep 15) | Selected best checkpoint on `975` `validation` images (`35.42%` mIoU) | **Any subset of the `6,935` `train` images is contaminated for Epoch-15-initialized checkpoints.** |
| **Experiment 03 (+5 ep)** | All `6,935` `train` images (oversampled, init from Ep 15) | Evaluated on `975` `validation` images (`35.15%` mIoU) | Official `975` validation set has informed model selection across Baseline, Exp 02, Exp 03, and Stages 6.2–6.4. |

### Corrected Evaluation Protocol
- **For `exp_04_unweighted_continuation_control` (initialized from Epoch 15):** Because all `6,935` training images were already seen during Epochs 1–15, an internal split of `train` is **not** an unseen holdout for Exp 04. Exp 04 is a **fixed-horizon 5-epoch control** (no hyperparameter search) evaluated on the official `975`-image validation split solely as a historical comparison against Exp 02 (`35.42%`).
- **For `exp_05` and `exp_06` (trained from ImageNet initialization):** A frozen `5,895` internal-train / `1,040` internal-dev split of the `6,935` training images (seed `42`, stratified on `WConccor`, `Rockpocket`, `Crack`) provides a genuine unseen internal development set for early stopping and hyperparameter selection before a single frozen evaluation on the official `975`-image validation set.
- **Reporting Precision:** Because the official `975`-image validation split has informed prior iterations, final comparisons must explicitly state this and avoid claiming zero-leakage test-set generalization (the `1,012` `testdev` split remains unannotated and unaccessed).

---

## 3. Task 4 — Letterbox Padding Audit (975 Validation Images, Exp 02)

We evaluated `experiments/exp_02_sqrt_weighted_bcedice/checkpoints/best_model.pth` across all `975` validation images (`255,590,400` pixels/channel) under both the historical `512x512` protocol and a separate **Padding-Masked Protocol** (excluding `pad_top`, `pad_bottom`, `pad_left`, `pad_right`):

- **Total Padding Area:** `66,425,344 / 255,590,400` pixels (**`25.99%`** of all `512x512` validation pixels).
- **Ground-Truth Pixels in Padding:** `0`
- **Predicted FP Pixels in Padding (summed across 19 classes):** `30,157` pixels (`0.0024%` FP rate in padding; largest contributors: `PEquipment` `12,048`, `Bearing` `5,149`, `Weathering` `2,793`, `Drainage` `2,245`, `Graffiti` `2,241`, `ACrack` `2,030`).
- **Standard `512x512` Macro mIoU:** **`0.354162`** (`35.42%` — historical protocol preserved unchanged).
- **Padding-Masked Macro mIoU:** **`0.354324`** (`35.43%` — separate clearly labeled protocol).
- **Delta (Padding-Masked $-$ Standard):** **`+0.000162`** (`+0.0162` percentage points).

**Conclusion:** Letterbox zero-padding does **not** materially distort Experiment 02's validation mIoU (`+0.000162` difference). Historical evaluation protocols remain unchanged.
