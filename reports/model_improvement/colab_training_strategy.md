# Google Colab Free-Tier (T4 GPU) Training & Resumption Strategy

**Target Environment:** Google Colab Free Tier (`NVIDIA Tesla T4`, 15–16 GB VRAM, typical session limit ~3–4 hours / idle disconnects).  
**Constraint:** No local NVIDIA GPU is available; all training runs execute on Colab with persistent Google Drive checkpointing.

---

## 1. Storage & I/O Optimization (Drive $\rightarrow$ Local Colab SSD)

Reading 6,935 training images + 6,935 JSON annotations directly from mounted Google Drive (`/content/drive/MyDrive/...`) causes severe FUSE I/O bottlenecks and stalls GPU utilization.

**Mandatory Colab Session Setup:**
1. Mount Google Drive at `/content/drive`.
2. Copy or extract the dataset archive (`dacl10k_v2_devphase`) into Colab's local ephemeral SSD (`/content/dacl10k_v2_devphase`) at the start of each session (~2–3 minutes).
3. Point `dataset.root_dir` in the experiment YAML to `/content/dacl10k_v2_devphase`.
4. Point `experiment.output_dir` directly to **Google Drive** (`/content/drive/MyDrive/bridge_ai_experiments/<unique_exp_name>/`) so every completed epoch is persisted off-instance immediately.

---

## 2. Memory Management & Throughput on T4 (15–16 GB VRAM)

| Technique | Implementation Detail | Benefit on T4 |
| :--- | :--- | :--- |
| **FP16 Mixed Precision (AMP)** | `torch.amp.autocast('cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')` | Reduces activation VRAM by ~40–45% and speeds up Tensor Core convolutions ~1.8–2.2x. |
| **Adaptive Batch Size + Gradient Accumulation** | `512x512`: `batch_size=8`, `grad_accum=1` (~4–6 GB VRAM). `640x640`: `batch_size=4`, `grad_accum=2` (~5.5–7.0 GB VRAM). `768x768` (if ever tested): `batch_size=2`, `grad_accum=4` (~7.5–9.5 GB VRAM). | Preserves effective batch size `8` while avoiding CUDA OOM on higher-resolution crops. |
| **DataLoader Workers** | `num_workers=2`, `pin_memory=True` | Prevents Colab 2-vCPU RAM exhaustion while keeping T4 fed. |
| **CUDA OOM Guard** | Catch `torch.cuda.OutOfMemoryError`, call `torch.cuda.empty_cache()`, and log actionable batch/resolution fallback. | Prevents silent notebook crashes. |

---

## 3. Atomic Epoch-Level Checkpointing & Safe Resume

To guarantee **zero lost epochs** on Colab disconnects without restarting completed epochs:

1. **Required Checkpoint Payload (`latest_checkpoint.pth` & `best_model.pth`):**
   Every epoch saves:
   - `epoch` (completed 1-indexed integer)
   - `model_state_dict`
   - `optimizer_state_dict`
   - `scheduler_state_dict`
   - `scaler_state_dict` (AMP `GradScaler` state)
   - `best_miou` and `val_metrics`
   - `config` (full YAML dict)
   - `rng_states`: `python_random`, `numpy_random`, `torch_cpu`, `torch_cuda_all`
   - `history` (per-epoch train/val loss, mIoU, LR)
2. **Atomic Write Pattern:** Write to `<dir>/latest_checkpoint.pth.tmp` and `os.replace()` to `<dir>/latest_checkpoint.pth` on Drive so a disconnect mid-save never corrupts the previous valid checkpoint.
3. **Unique Experiment Directories:** Each experiment writes to its own dedicated folder (`exp_04_...`, `exp_05_...`, `exp_06_...`), never touching `segmentation_baseline/` or `exp_02_sqrt_weighted_bcedice/`.

---

## 4. Colab Disconnect Restart & Verification Procedure

### Restart Instructions (After Disconnect)
1. Reconnect Colab runtime and verify T4 GPU (`nvidia-smi`).
2. Mount Google Drive and re-stage `/content/dacl10k_v2_devphase` to local Colab SSD.
3. Launch training with `--resume`:
   ```bash
   python src/segmentation/train.py \
     --config configs/<experiment_config>.yaml \
     --resume /content/drive/MyDrive/bridge_ai_experiments/<exp_name>/checkpoints/latest_checkpoint.pth
   ```
4. The trainer restores `epoch`, `model`, `optimizer`, `scheduler`, `scaler`, and `rng_states`, resuming cleanly at `epoch + 1`.

### Post-Resume Checkpoint Verification Checklist
Before accepting any resumed run:
- [ ] Verify log line confirms `Resuming from epoch K` and starts at `epoch K + 1` (no duplicate epoch `K`).
- [ ] Verify `optimizer` LR matches the expected `CosineAnnealingLR` value for `epoch K + 1`.
- [ ] Verify `best_miou` carried forward matches `training_history.json` on Drive.
- [ ] Verify `train_loss` and `val_loss` are finite (no `NaN`/`Inf` from AMP scaler mismatch).
