# Experiment 05 — Durable External Backup and Recovery Plan

## 1. Purpose
Kaggle Notebook `/kaggle/working` storage is ephemeral across session resets and timeouts, and relying solely on **Kaggle Save Version** risks losing completed epochs if a 9–12 hour GPU session times out or disconnects mid-run. Experiment 05 implements an automatic, per-epoch external backup and recovery pipeline in `src/segmentation/checkpoint_backup.py`, wired directly into `src/segmentation/train.py`.

## 2. Backup Architecture
- **Module:** `src/segmentation/checkpoint_backup.py`
- **Supported Backends:**
  1. `kaggle_dataset` (Production Kaggle): Syncs checkpoints and training logs after every completed epoch to a **Private Kaggle Dataset** (`<KAGGLE_USERNAME>/bridge-ai-exp05-checkpoints`) via `kaggle datasets version` (or `kaggle datasets create` on first epoch).
  2. `local_mirror` (Local/Drive/Verification): Mirrors the same files atomically (`.tmp` + `os.replace`) to a persistent local or mounted directory with a `backup_manifest.json`.
- **Synced Artifacts per Epoch:**
  - `checkpoints/latest_checkpoint.pth` (model, optimizer, scheduler, AMP scaler, RNG states, epoch, best_miou, history)
  - `checkpoints/best_model.pth`
  - `training_history.json`
  - `val_metrics_history.csv`
  - `val_metrics_latest.csv`
  - `train.log`

## 3. Kaggle Credentials & Fail-Fast Check
- `Exp_05_Kaggle_Training.ipynb` (Cell 4) loads `KAGGLE_USERNAME` and `KAGGLE_KEY` from **Kaggle Secrets** (`kaggle_secrets.UserSecretsClient`) and calls `check_backup_destination_ready(BACKUP_CFG)`.
- If credentials or the `kaggle` CLI are missing, the notebook raises a `BLOCKED` error immediately before launching training.

## 4. Recovery & Resume Workflow
1. On a new or restarted Kaggle session, Cell 6 checks for `/kaggle/working/experiments/exp_05_highres_defect_crop/checkpoints/latest_checkpoint.pth`.
2. If absent, `restore_experiment_backup(EXP_DIR, BACKUP_CFG)` downloads the latest Private Kaggle Dataset version, restores the files into `EXP_DIR`, and verifies that `latest_checkpoint.pth` loads cleanly on CPU (`weights_only=False`) with all required keys (`epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `rng_states`, `best_miou`).
3. Cell 8 automatically appends `--resume <EXP_DIR>/checkpoints/latest_checkpoint.pth` so training resumes from `epoch + 1` without repeating completed epochs.

## 5. Local Verification Status
- **Verified locally (`local_mirror` backend + end-to-end `train.py` smoke test):**
  - Epoch 1 atomic checkpoint + `local_mirror` backup sync -> simulated `/kaggle/working` wipe -> `restore_experiment_backup` recovery -> Epoch 2 `--resume` continuation passed cleanly.
- **Live Kaggle Dataset API sync:** Not live-tested in this local environment because `kaggle` CLI and `KAGGLE_USERNAME`/`KAGGLE_KEY` credentials are not present locally; must be verified on Kaggle after adding Kaggle Secrets in Cell 4.
