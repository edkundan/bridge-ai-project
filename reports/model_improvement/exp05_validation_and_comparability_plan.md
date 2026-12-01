# Experiment 05 — Validation and Comparability Plan

## 1. Scientific Objective
Investigate whether training `DeepLabV3Plus (ResNet34)` at **640×640 resolution with defect-focused native-resolution cropping** improves segmentation of thin/rare bridge defects (`Crack`, `Cavity`, `ExposedRebars`, `Spalling`, `Rockpocket`, `WConccor`) over the 512×512 letterbox models:
- **Baseline (15 epochs, 512×512 letterbox):** `33.84%` macro mIoU
- **Exp 02 (15+5 epochs, 512×512 weighted):** `35.42%` macro mIoU
- **Exp 04 (15+5 epochs, 512×512 unweighted control):** `35.08%` macro mIoU

## 2. Leakage Prevention: Internal Train/Dev Split
- To prevent hyperparameter/epoch selection from leaking the 975-image official `validation` split, Exp 05 uses `build_internal_train_dev_split(root_dir, dev_fraction=0.15, seed=42)` in `src/data/dataset.py`.
- The 6,935-image official `train` partition is deterministically split into **5,895 internal-train** and **1,040 internal-dev** images, stratified by the rarest present class in each image, with **zero filename overlap**.
- During the 20-epoch training run, `best_model.pth` selection is performed exclusively on the **1,040-image internal-dev** set using deterministic `640x640` letterbox preprocessing (no augmentation, no random cropping, unweighted).

## 3. Defect-Focused Cropping Design (Training Only)
- Implemented in `defect_focused_crop(...)` (`src/data/dataset.py`).
- With probability `defect_crop_prob = 0.75`, a `640x640` window is sampled at native image resolution anchored on a positive pixel of one of the present target classes (`Crack`, `Cavity`, `ExposedRebars`, `Spalling`, `Rockpocket`, `WConccor`; fallback to any present class if none of the 6 are present).
- Identical `(y1:y1+640, x1:x1+640)` slicing is applied to both RGB image and 19-channel binary mask; images smaller than `640` on either axis are symmetrically zero-padded (`pad_value=0` for image and `0` for mask) with zero interpolation, preserving exact pixel alignment across all 19 independent sigmoid channels.

## 4. Comparability & Evaluation Protocol
1. **Protocol Parity:** All 19 `DACL10K_CLASSES` and the fixed `0.50` sigmoid threshold are preserved.
2. **Single Frozen Official Validation:** After training completes on the internal split, `Exp_05_Kaggle_Training.ipynb` (Cell 9) runs **one frozen evaluation** of `best_model.pth` on the official 975-image `validation` split at `640x640` letterbox resolution.
3. **Resolution Caveat:** Because Exp 05 evaluates at `640x640` letterbox while Baseline / Exp 02 / Exp 04 evaluated at `512x512` letterbox, any gain reflects the combined effect of `640x640` input resolution and defect-focused training crops rather than cropping alone.
