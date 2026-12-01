# Stage 8 — Experiment Comparability Matrix (Baseline vs. Exp 02 vs. Exp 03 vs. Exp 04)

## 1. Why Experiment 03 Is NOT an Unweighted Continuation-Only Control

Although Experiment 03 (`exp_03_rare_class_sampling`, `35.15%` mIoU) used unweighted `CombinedBCEDiceLoss` for 5 epochs from the Baseline Epoch-15 checkpoint, it **simultaneously enabled `WeightedRandomSampler`** (oversampling `WConccor` $2.53\times$, `Rockpocket` $2.18\times$, and `Crack` $1.31\times$ with replacement). Therefore, Exp 03 confounds *additional epochs* with *rare-class oversampling* and cannot serve as a clean unweighted continuation control for Exp 02 (`35.42%`).

---

## 2. Side-by-Side Configuration Comparison

| Parameter | Stage 1 Baseline (`colab_training.yaml`) | Experiment 02 (`exp_02_sqrt_weighted_bcedice.yaml`) | Experiment 03 (`exp_03_rare_class_sampling.yaml`) | **Proposed Experiment 04 (`exp_04_unweighted_continuation_control`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture & Encoder** | `DeepLabV3Plus` / `resnet34` | `DeepLabV3Plus` / `resnet34` | `DeepLabV3Plus` / `resnet34` | **`DeepLabV3Plus` / `resnet34`** (Matched) |
| **Initialization** | ImageNet | Drive Baseline Ep 15 (`0.3384`) | Drive Baseline Ep 15 (`0.3384`) | **Drive Baseline Ep 15 (`0.3384`)** *(Blocked locally until verified on Drive)* |
| **Input Size & Preprocessing** | `512x512` letterbox | `512x512` letterbox | `512x512` letterbox | **`512x512` letterbox** (Matched) |
| **Data Sampling** | Uniform (`shuffle=True`) | Uniform (`shuffle=True`) | `WeightedRandomSampler` (`max_weight=4.0`) | **Uniform (`shuffle=True`)** (Matched to Exp 02) |
| **Augmentation** | Standard train aug | Standard train aug | Standard train aug | **Standard train aug** (Matched) |
| **Loss Function** | `CombinedBCEDiceLoss` (unweighted) | `ClassWeightedBCEDiceLoss` (`w_c` in `[0.2538, 2.3887]`) | `CombinedBCEDiceLoss` (unweighted) | **`CombinedBCEDiceLoss` (unweighted)** *(Isolated treatment difference)* |
| **Additional Epochs** | 15 | 5 | 5 | **5** (Matched) |
| **Optimizer & LR** | `AdamW` (`1e-4`), WD `1e-4` | `AdamW` (`5e-5`), WD `1e-4` | `AdamW` (`5e-5`), WD `1e-4` | **`AdamW` (`5e-5`), WD `1e-4`** (Matched) |
| **Scheduler** | Single-cycle `CosineAnnealingLR` | Single-cycle `CosineAnnealingLR` | Single-cycle `CosineAnnealingLR` | **Single-cycle `CosineAnnealingLR`** (Matched) |
| **Batch Size / Precision** | `batch_size=8`, FP32 | `batch_size=8`, FP32 | `batch_size=8`, FP32 | **`batch_size=8`, FP16 AMP** *(See unavoidable difference below)* |
| **Seed & Threshold** | Seed `42`, $\tau=0.50$ | Seed `42`, $\tau=0.50$ | Seed `42`, $\tau=0.50$ | **Seed `42`, $\tau=0.50$** (Matched) |
| **Output Directory** | `.../segmentation_baseline` | `.../exp_02_sqrt_weighted_bcedice` | `.../exp_03_rare_class_sampling` | **`.../exp_04_unweighted_continuation_control`** (Isolated) |

---

## 3. Documented Unavoidable Differences

1. **FP16 AMP on Colab T4 vs. Historical FP32:** Enabling `torch.amp.autocast('cuda')` + `GradScaler` reduces VRAM and speeds up T4 execution. While numerically close to FP32, minor floating-point differences are possible; if strict FP32 parity is desired for the short 5-epoch Exp 04 run (~25–30 min in FP32 at `batch_size=8`), `training.amp: false` can be toggled in the YAML without OOM on a 15–16 GB T4.
2. **Drive Checkpoint Dependency:** Exp 04 is **blocked** from executing until `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth` is verified to have `epoch == 15` and `best_miou == 0.3384` inside Colab.
