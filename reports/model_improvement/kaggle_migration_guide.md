# Stage 8 — Kaggle Migration Guide (Experiment 04)

Because Google Colab's free T4 quota is exhausted, Experiment 04 (`exp_04_unweighted_continuation_control`) and subsequent Stage 8 experiments are migrated to **Kaggle Notebooks** (free-tier `GPU T4` / `GPU T4 x2`, 15–16 GB VRAM per GPU).

---

## 1. Private Dataset Upload Requirements (DACL10K-v2)

> [!CAUTION]
> **License Restriction (`CC BY-NC 4.0`):** DACL10K-v2 is restricted to non-commercial research use. **Always upload it as a PRIVATE Kaggle Dataset**—never make it public.

1. Compress or upload `dacl10k_v2_devphase/` preserving the exact directory structure:
   - `images/train/` (`6,935` `.jpg` files)
   - `annotations/train/` (`6,935` `.json` files)
   - `images/validation/` (`975` `.jpg` files)
   - `annotations/validation/` (`975` `.json` files)
2. Set visibility to **Private** (recommended slug: `dacl10k-v2-devphase`).
3. Verify after attaching in Kaggle that `/kaggle/input/<slug>/images/train` has `6,935` images and `validation` has `975` images (Cell 3 of `Exp_04_Kaggle_Training.ipynb` checks this automatically).

---

## 2. Private Baseline Checkpoint Upload Requirements

1. Download the actual Epoch 15 baseline checkpoint from Google Drive:
   `/content/drive/MyDrive/bridge_ai_experiments/segmentation_baseline/checkpoints/best_model.pth`
2. Upload `best_model.pth` as a **Private** Kaggle Dataset (recommended slug: `bridge-ai-baseline-ep15`).
3. Do **not** use the local `experiments/segmentation_baseline/checkpoints/best_model.pth` (that file is only Epoch 1 at `0.1656` mIoU).
4. Cell 4 of `Exp_04_Kaggle_Training.ipynb` verifies `epoch == 15`, `best_miou == 0.3384`, and `model.load_state_dict(..., strict=True)`.

---

## 3. Kaggle Notebook Setup Steps

1. Create a new Kaggle Notebook and import `notebooks/Exp_04_Kaggle_Training.ipynb` (or clone from `https://github.com/edkundan/bridge-ai-project.git`, commit `f92b982` or newer).
2. In **Settings**:
   - **Accelerator:** `GPU T4` (or `GPU T4 x2`; single-GPU `cuda:0` is used cleanly).
   - **Internet:** `On` (needed to `git clone` and `pip install segmentation-models-pytorch==0.5.0`).
   - **Add Input:** Attach both private datasets (`dacl10k-v2-devphase` and `bridge-ai-baseline-ep15`).
3. Run **Cells 1–5** to verify GPU, dataset counts, Epoch 15 checkpoint compatibility, and the lightweight 2-epoch init/resume smoke test.
4. Run **Cell 6** (or click **Save Version -> Save & Run All** for unattended execution) to run the 5-epoch Experiment 04 control (`512x512`, `batch_size=8`, `AdamW` `lr=5e-5`, unweighted `CombinedBCEDiceLoss`, `amp=true`, seed `42`, $\tau=0.50$).
