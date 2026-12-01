# Stage 8 — Controlled Experiment Matrix (Google Colab T4)

All experiments preserve the **19 independent sigmoid classes** (`DACL10K_CLASSES`), threshold **$\tau = 0.50$**, seed **`42`**, and immutable Experiment 02 (`35.42%` mIoU) artifacts.

| ID | Experiment Name | Priority | Model / Encoder | Input Resolution & Preprocessing | Loss & Sampling | Optimizer & Schedule | Batch / Grad Accum / AMP | Est. T4 VRAM | Epochs & Resume Policy | Dedicated Output Directory |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Ref 0** | `segmentation_baseline` *(Immutable)* | Ref | DeepLabV3+ ResNet34 | `512x512` letterbox | Unweighted `CombinedBCEDiceLoss` | `AdamW` (`1e-4`), Cosine | BS 8, FP32 | — | 15 epochs (`33.84%` mIoU) | `experiments/segmentation_baseline/` |
| **Ref 2** | `exp_02_sqrt_weighted_bcedice` *(Immutable)* | Ref | DeepLabV3+ ResNet34 | `512x512` letterbox | `ClassWeightedBCEDiceLoss` | `AdamW` (`5e-5`), Cosine | BS 8, FP32 | — | +5 epochs from Ref 0 (`35.42%` mIoU) | `experiments/exp_02_sqrt_weighted_bcedice/` |
| **Exp 1** | `exp_04_unweighted_continuation_control` | **1** | DeepLabV3+ ResNet34 (init from Ref 0 Ep 15) | `512x512` letterbox | **Unweighted** `CombinedBCEDiceLoss` | `AdamW` (`5e-5`), single-cycle `CosineAnnealingLR` | BS 8, Accum 1, **FP16 AMP** | ~3.5–4.2 GB | **5 epochs** (Ep 16–20), epoch-level Drive save | `experiments/exp_04_unweighted_continuation_control/` |
| **Exp 2** | `exp_05_highres_defect_crop_deeplabv3plus` | **2** | DeepLabV3+ ResNet34 (ImageNet or Ref 0 init) | **`640x640`** (50% defect-focused crop + 50% letterbox) | `CombinedBCEDiceLoss` (or best loss from Exp 1) | `AdamW` (`1e-4` / `5e-5`), single-cycle `CosineAnnealingLR` | BS 4, **Accum 2** (eff. 8), **FP16 AMP** | ~5.5–7.0 GB | **15–20 epochs** (early stop patience 5), resumable | `experiments/exp_05_highres_defect_crop_deeplabv3plus/` |
| **Exp 3** | `exp_06_segformer_b0_multilabel` | **3** | `smp.Segformer` (`mit_b0`, ImageNet) | `512x512` letterbox | `CombinedBCEDiceLoss` (or best loss from Exp 1) | `AdamW` (`6e-5`), single-cycle `CosineAnnealingLR` | BS 8, Accum 1, **FP16 AMP** | ~4.5–6.0 GB | **20 epochs** (early stop patience 5), resumable | `experiments/exp_06_segformer_b0_multilabel/` |

---

## Required Per-Experiment Tracked Metrics (All 19 Classes)

Every experiment logs and evaluates identically:
1. **Macro Aggregates:** `mIoU_all_classes` (19 classes), `macro_dice`, `macro_precision`, `macro_recall`, `val_loss`.
2. **Per-Class Metrics (All 19 Classes):** `iou`, `dice`, `precision`, `recall`, `tp`, `fp`, `fn`, `gt_pixels`, `pred_pixels`.
3. **Safety-Relevant Defect Focus:** Dedicated tracking of false-negative (`FN`) pixels and IoU/Recall on `Crack`, `Spalling`, and `ExposedRebars` (plus `Cavity`, `Rockpocket`, `WConccor`).
