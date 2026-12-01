# Stage 8 — Controlled Segmentation Improvement Research Plan

**Project:** Explainable AI-Based Bridge Defect Severity Assessment and Risk-Based Maintenance Prioritization  
**Repository:** `bridge-ai-project`  
**Target Hardware:** Google Colab (Free-tier NVIDIA T4 15–16 GB VRAM, session-time constrained; **no local RTX 4060 / local NVIDIA GPU available**)  
**Immutable Baselines:** Stage 1 Baseline (`33.84%` mIoU, 15 epochs), Experiment 02 (`35.42%` mIoU, +5 weighted fine-tuning epochs), Experiment 03 (`35.15%` mIoU, +5 rare-class sampling epochs), and all Stage 0–7 reports/manuscripts remain untouched.

---

## 1. Comprehensive Codebase & Convergence Audit (Task 1 & Task 2)

An audit of `src/data/dataset.py`, `src/data/mask_converter.py`, `src/segmentation/train.py`, `src/segmentation/evaluate.py`, and saved checkpoints identified four structural bottlenecks:

### 1.1 Preprocessing & Ground-Truth Rasterization Audit
- **Polygon Rasterization (`src/data/mask_converter.py`):** Polygons are clipped to `[0, width-1] x [0, height-1]`, rounded to integer vertices, and filled with `cv2.fillPoly(..., color=1)` at native resolution. Same-class polygons are unioned; cross-class overlaps remain independent positive channels across all 19 canonical `DACL10K_CLASSES`.
- **Letterbox Resolution Loss (`src/data/dataset.py`):** Native DACL10K-v2 images average `1,965.7 x 1,596.7` px (up to `6,000 x 5,152` px). Resizing to `512 x 512` applies an average `0.26x` linear downscale (`~15x` area reduction) with `cv2.INTER_LINEAR` on images and `cv2.INTER_NEAREST` on binary masks. Consequently, thin 1–3 px `Crack` annotations and small `Cavity` regions (median `512x512` area `41.2 px`) suffer severe discretization loss before reaching the network.
- **Unmasked Letterbox Padding:** Symmetric zero-padding (`pad_top`, `pad_bottom`, `pad_left`, `pad_right`—up to 25% of the `512 x 512` tensor for 4:3 images) is **not** masked out in `CombinedBCEDiceLoss`, `ClassWeightedBCEDiceLoss`, or `SegmentationEvaluator`. Padding pixels contribute to background gradients and false-positive denominators (e.g., 19 FP pixels in padding on `dacl10k_v2_validation_0097` in Stage 6.4).

### 1.2 Evaluation Metric Audit (`src/segmentation/evaluate.py`)
- `SegmentationEvaluator` accumulates dataset-wide `TP`, `FP`, `FN` counts across all `975 x 512 x 512 = 255,590,400` pixels per channel at sigmoid threshold $\tau = 0.50$, computing per-class IoU, Dice, Precision, Recall, and 19-class macro mIoU. All future experiments must preserve this exact 19-class independent sigmoid evaluation protocol.

### 1.3 Checkpoint & Convergence History Audit — Is the Model Undertrained?
- **Local Artifact Gap:** Only Epoch 1 (`0.1656` mIoU) of `segmentation_baseline` and Epoch 5 (`0.3542` mIoU) of `exp_02_sqrt_weighted_bcedice` are stored locally; full Colab epoch-by-epoch histories were not synced locally.
- **Strong Evidence of Undertraining:**
  1. The Stage 1 Baseline trained for only **15 epochs** (`batch_size=8`), whereas 19-class dense segmentation typically requires 40–80 epochs to stabilize.
  2. Experiment 02 resumed from Epoch 15 for only **5 epochs** (`lr=5e-5`) and gained `+1.58` percentage points (`33.84% -> 35.42%`), peaking at the final epoch (Epoch 5).
  3. Experiment 03 (`exp_03_rare_class_sampling`, using **unweighted** `CombinedBCEDiceLoss` + rare-class oversampling for 5 epochs from the same Epoch-15 checkpoint) independently reached **`35.15%` mIoU** (`+1.31` percentage points).
  4. Because *both* weighted fine-tuning (Exp 02) and unweighted oversampling fine-tuning (Exp 03) improved by 1.3–1.6% in 5 epochs, **the Epoch-15 baseline was almost certainly undertrained**. A matched 20-epoch unweighted continuation control is mandatory before pursuing architectural changes.

---

## 2. Scientific & Leakage Governance Protocol (Tasks 7–11)

1. **Multi-Label Sigmoid Preservation:** All experiments strictly preserve the 19 independent binary sigmoid channels (`num_classes=19`, $\tau = 0.50$) and overlapping multi-label annotations. Mutually exclusive softmax is prohibited.
2. **Internal Development Split vs. Official Validation:** Because the official 975-image DACL10K-v2 validation set has already informed Baseline, Exp 02, Exp 03, and Stages 6.2–6.4, exploratory hyperparameter tuning and early stopping will use a **frozen, training-derived internal split** of the 6,935 training images (`5,895` internal-train / `1,040` internal-dev, seed `42`, stratified on rare classes `WConccor`, `Rockpocket`, `Crack`). Once the final configuration is frozen, a single deterministic evaluation will be reported on the **official 975-image validation split** across all 19 classes.
3. **Immutable Baselines & Honest Reporting:** Unique experiment directories (`experiments/exp_04_...`, `exp_05_...`, `exp_06_...`) will be used. No performance targets (such as 40%+ mIoU) are assumed or promised; negative or null results will be reported honestly.

---

## 3. Bounded Three-Experiment Plan (Prioritized for Colab T4)

### Experiment 1 (Priority 1): `exp_04_unweighted_continuation_control`
- **Objective:** Matched 20-epoch unweighted continuation control to isolate *training duration* from *class-weighted loss*.
- **Setup:** Initialize from the preserved Baseline Epoch-15 checkpoint (`33.84%` mIoU); train for **5 additional epochs** (total 20 epochs) using unweighted `CombinedBCEDiceLoss`, `AdamW` ($\text{lr}=5\times 10^{-5}$, weight decay $10^{-4}$), single-cycle `CosineAnnealingLR`, `512x512` letterbox, FP16 AMP (`batch_size=8`), seed `42`.
- **Colab T4 Footprint:** ~3.5–4.2 GB VRAM; ~12–15 minutes total for 5 epochs.
- **Interpretation:** If Exp 04 reaches $\approx 35.0\%\text{--}35.5\%$ mIoU, Exp 02's gain was largely undertraining rather than loss weighting.

### Experiment 2 (Priority 2): `exp_05_highres_defect_crop_deeplabv3plus`
- **Objective:** Mitigate resolution loss on thin `Crack` (`0.2008` IoU), `Cavity` (`0.2050`), `Spalling` (`0.3830`), and `ExposedRebars` (`0.3663`).
- **Resolution Feasibility on Colab T4 (15–16 GB VRAM):**
  - `640x640` with FP16 AMP + `batch_size=4` + `grad_accum_steps=2` (effective batch 8): ~5.5–7.0 GB VRAM (safe, ~8–10 min/epoch).
  - `768x768` with FP16 AMP + `batch_size=2` + `grad_accum_steps=4`: ~7.5–9.5 GB VRAM (feasible, but ~2.25x slower per epoch than `512x512`, increasing Colab disconnect risk).
- **Recommended Design:** Train `DeepLabV3+ ResNet34` at **`640x640`** using defect-focused crops (sampling `640x640` crops from native/half-resolution images centered on `Crack`/`Cavity`/`ExposedRebars`/`Spalling` with 50% probability and standard letterbox `640x640` otherwise) for 15–20 epochs with epoch-level Drive checkpointing. Validate at `640x640` letterbox using the identical 19-class `SegmentationEvaluator` at $\tau = 0.50$.

### Experiment 3 (Priority 3): `exp_06_segformer_b0_multilabel`
- **Objective:** Evaluate whether a hierarchical Transformer encoder (`smp.Segformer`, `mit_b0` encoder, ~3.7M parameters, ImageNet pretrained) improves thin-crack continuity and reduces false-positive surface confusion (`Rust`/`Wetspot`/`Weathering`) compared to `DeepLabV3+ ResNet34` (22.4M parameters).
- **Colab T4 Feasibility:** `segmentation_models_pytorch 0.5.0` natively includes `smp.Segformer` and `mit_b0`–`mit_b5`. At `512x512` with FP16 AMP + `batch_size=8`, `SegFormer-B0` uses ~4.5–6.0 GB VRAM and trains within Colab Free session limits. (`SegFormer-B2` is deferred unless `B0` shows clear promise and session budget permits.)

---

## 4. Stopping Rule & End-to-End Regression Evaluation (Task 12)

- **Reproducible Stopping Rule:**
  1. Monitor `internal_dev_miou` every epoch with `early_stopping_patience = 5` epochs (minimum improvement $\Delta \ge 0.0020$ mIoU) and `max_epochs = 20` per experiment.
  2. **Promotion Gate:** A candidate model is promoted over Experiment 02 (`35.42%`) only if it achieves higher 19-class macro mIoU on the frozen official validation evaluation **without** regressing `Crack`, `Spalling`, or `ExposedRebars` recall/IoU.
- **Full End-to-End Regression Suite (If Promoted):**
  1. Run full 975-image evaluation (macro mIoU, all 19 per-class IoU/Dice/Precision/Recall, plus FN breakdown on `Crack`, `Spalling`, `ExposedRebars`).
  2. Re-run Stage 6.2 qualitative evaluation (10 figures), Stage 6.3 ranking sensitivity, Stage 6.4 multi-image validation (`0021`, `0097`, `0819`, `0065`, `images.jpeg`), and `unittest discover -s tests` (96 tests).
