# Stage 8 — Kaggle Checkpoint Durability & Recovery Strategy

> [!WARNING]
> **Ephemeral Working Storage:** Unlike Google Drive, `/kaggle/working/` is **ephemeral** across interactive Kaggle sessions. If an interactive session times out or resets without saving a Notebook Version or pushing outputs externally, files in `/kaggle/working/` can be lost.

---

## 1. Per-Epoch Atomic Checkpointing (`src/segmentation/train.py`)

Every completed epoch atomically writes (`.tmp` + `os.replace`) to `/kaggle/working/experiments/exp_04_unweighted_continuation_control/`:
- `checkpoints/latest_checkpoint.pth`: `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `rng_states`, `best_miou`, `history`, `config`.
- `checkpoints/best_model.pth`: Best validation mIoU weights and per-class `val_metrics`.
- `training_history.json`, `val_metrics_epoch_XXX.csv`, `val_metrics_history.csv`, `train.log`.

Never overwrite `segmentation_baseline`, `exp_02_sqrt_weighted_bcedice`, or `exp_03_rare_class_sampling`.

---

## 2. Recommended Persistence Methods Across Kaggle Sessions

1. **Primary (Recommended): Kaggle "Save & Run All" (Batch Version)**
   - Clicking **Save Version -> Save & Run All** runs the notebook headlessly (up to 12 hours on GPU) and **automatically persists all `/kaggle/working/` outputs** into the saved Notebook Version.
   - To resume from a previous version's output in a new session, attach the saved Notebook Output via `+ Add Input -> Notebook Output` and run Cell 7 (`--resume`).
2. **Interactive Fallback: "Quick Save"**
   - If running interactively, periodically click **Save Version -> Quick Save** (with "Save output for this version" enabled) after epochs complete.
3. **Optional Private Kaggle Dataset Push (Kaggle API)**
   - Using Kaggle Secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`), you can push `/kaggle/working/experiments/exp_04_unweighted_continuation_control/` to a **private** Kaggle dataset (`kaggle datasets version -p ... -m "epoch K"`).
   - **Durability Warning:** If neither Save Version nor Kaggle API upload is performed before an interactive session disconnects, checkpoint durability **cannot** be guaranteed.
