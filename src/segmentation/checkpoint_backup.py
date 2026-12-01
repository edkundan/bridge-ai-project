"""
Durable external checkpoint backup and recovery for Kaggle / remote GPU training.
Does not depend solely on Kaggle Save Version: syncs epoch-level checkpoints
and training logs to a Private Kaggle Dataset (via Kaggle API) or a local mirror
directory, with built-in integrity verification and recovery.
"""

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

BACKUP_FILES_DEFAULT = [
    "checkpoints/latest_checkpoint.pth",
    "checkpoints/best_model.pth",
    "training_history.json",
    "val_metrics_history.csv",
    "val_metrics_latest.csv",
    "train.log",
]


def has_kaggle_credentials() -> Tuple[bool, str]:
    """Checks whether Kaggle API credentials are available in env or ~/.kaggle/kaggle.json."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True, "env:KAGGLE_USERNAME+KAGGLE_KEY"
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists() and kaggle_json.is_file():
        return True, str(kaggle_json)
    return False, "Missing KAGGLE_USERNAME/KAGGLE_KEY environment variables and ~/.kaggle/kaggle.json"


def check_backup_destination_ready(backup_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validates whether the configured external backup destination is reachable/configured.
    Returns a dict with keys: ready (bool), backend (str), reason (str).
    """
    cfg = backup_cfg or {}
    if not cfg.get("enabled", False):
        return {"ready": False, "backend": "disabled", "reason": "external_backup.enabled is False"}

    backend = str(cfg.get("backend", "kaggle_dataset"))
    if backend == "kaggle_dataset":
        dataset_slug = cfg.get("dataset_slug")
        if not dataset_slug or "/" not in str(dataset_slug):
            return {
                "ready": False,
                "backend": backend,
                "reason": "Invalid or missing external_backup.dataset_slug (expected '<username>/<dataset-slug>')",
            }
        has_creds, cred_info = has_kaggle_credentials()
        if not has_creds:
            return {"ready": False, "backend": backend, "reason": cred_info}
        kaggle_bin = shutil.which("kaggle")
        if not kaggle_bin:
            return {
                "ready": False,
                "backend": backend,
                "reason": "'kaggle' CLI executable not found on PATH (install with `pip install kaggle`).",
            }
        return {"ready": True, "backend": backend, "reason": f"Kaggle API ready ({cred_info})"}

    if backend == "local_mirror":
        mirror_dir = cfg.get("mirror_dir")
        if not mirror_dir:
            return {"ready": False, "backend": backend, "reason": "Missing external_backup.mirror_dir"}
        return {"ready": True, "backend": backend, "reason": f"Local mirror ready ({mirror_dir})"}

    return {"ready": False, "backend": backend, "reason": f"Unsupported backup backend: {backend}"}


def _stage_backup_files(exp_dir: Path, staging_dir: Path, files_to_sync: Optional[List[str]] = None) -> List[str]:
    """Copies existing experiment artifacts into a clean staging directory."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    targets = files_to_sync or BACKUP_FILES_DEFAULT
    copied: List[str] = []
    for rel_path in targets:
        src = exp_dir / rel_path
        if src.exists() and src.is_file():
            dst = staging_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
            copied.append(rel_path)
    return copied


def sync_experiment_backup(
    exp_dir: Path,
    backup_cfg: Optional[Dict[str, Any]],
    epoch: Optional[int] = None,
    message: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Syncs checkpoints and training logs to the configured external backup destination.
    Never raises on transient network failure unless raise_on_error=True in config;
    returns a structured status dictionary.
    """
    cfg = backup_cfg or {}
    status = check_backup_destination_ready(cfg)
    if not status["ready"]:
        logger.warning(f"External backup skipped/blocked: {status['reason']}")
        return {"ok": False, "backend": status["backend"], "reason": status["reason"], "copied_files": []}

    backend = status["backend"]
    exp_dir = Path(exp_dir)
    files_to_sync = cfg.get("files", BACKUP_FILES_DEFAULT)
    commit_msg = message or (f"Epoch {epoch:03d} checkpoint backup" if epoch is not None else "Checkpoint backup")

    if backend == "local_mirror":
        mirror_dir = Path(cfg["mirror_dir"])
        copied = _stage_backup_files(exp_dir, mirror_dir, files_to_sync)
        manifest = {"epoch": epoch, "message": commit_msg, "files": copied}
        with open(mirror_dir / "backup_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info(f"[Backup:local_mirror] Synced {len(copied)} file(s) to {mirror_dir}")
        return {"ok": True, "backend": backend, "destination": str(mirror_dir), "copied_files": copied}

    # backend == "kaggle_dataset"
    dataset_slug = str(cfg["dataset_slug"])
    staging_dir = Path(cfg.get("staging_dir", exp_dir / "_backup_staging"))
    copied = _stage_backup_files(exp_dir, staging_dir, files_to_sync)
    if not copied:
        return {"ok": False, "backend": backend, "reason": "No checkpoint/log files found to sync.", "copied_files": []}

    title = str(cfg.get("dataset_title", dataset_slug.split("/")[-1].replace("-", " ").title()))
    meta_path = staging_dir / "dataset-metadata.json"
    meta_payload = {
        "title": title,
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    # Try creating a new version first; if dataset does not exist yet, create it as private (-p is default private)
    version_cmd = [
        "kaggle", "datasets", "version",
        "-p", str(staging_dir),
        "-m", commit_msg,
        "--dir-mode", "zip",
    ]
    res = subprocess.run(version_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        stderr_lower = (res.stderr or "").lower()
        if "404" in stderr_lower or "not found" in stderr_lower or "does not exist" in stderr_lower:
            create_cmd = ["kaggle", "datasets", "create", "-p", str(staging_dir), "--dir-mode", "zip"]
            res = subprocess.run(create_cmd, capture_output=True, text=True)

    if res.returncode != 0:
        err_msg = (res.stderr or res.stdout or "Unknown kaggle CLI error").strip()
        logger.error(f"[Backup:kaggle_dataset] Failed: {err_msg}")
        if cfg.get("raise_on_error", False):
            raise RuntimeError(f"External Kaggle backup failed: {err_msg}")
        return {"ok": False, "backend": backend, "reason": err_msg, "copied_files": copied}

    logger.info(f"[Backup:kaggle_dataset] Synced {len(copied)} file(s) to {dataset_slug} ({commit_msg})")
    return {"ok": True, "backend": backend, "destination": dataset_slug, "copied_files": copied}


def restore_experiment_backup(
    exp_dir: Path,
    backup_cfg: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Restores checkpoint and history files from the configured external backup
    destination into `exp_dir` and validates `latest_checkpoint.pth` integrity.
    """
    cfg = backup_cfg or {}
    status = check_backup_destination_ready(cfg)
    if not status["ready"]:
        return {"ok": False, "reason": status["reason"]}

    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    backend = status["backend"]

    if backend == "local_mirror":
        mirror_dir = Path(cfg["mirror_dir"])
        if not mirror_dir.exists():
            return {"ok": False, "reason": f"Mirror directory does not exist: {mirror_dir}"}
        restored: List[str] = []
        for rel_path in cfg.get("files", BACKUP_FILES_DEFAULT):
            src = mirror_dir / rel_path
            if src.exists() and src.is_file():
                dst = exp_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                restored.append(rel_path)
    else:
        dataset_slug = str(cfg["dataset_slug"])
        dl_dir = exp_dir / "_backup_restore"
        dl_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(dl_dir), "--unzip", "--force"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            err_msg = (res.stderr or res.stdout or "Unknown kaggle download error").strip()
            return {"ok": False, "reason": err_msg}
        restored = []
        for rel_path in cfg.get("files", BACKUP_FILES_DEFAULT):
            src = dl_dir / rel_path
            if not src.exists():
                # Kaggle zip may flatten paths depending on --dir-mode
                flat_src = dl_dir / Path(rel_path).name
                if flat_src.exists():
                    src = flat_src
            if src.exists() and src.is_file():
                dst = exp_dir / rel_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                restored.append(rel_path)

    latest_ckpt = exp_dir / "checkpoints" / "latest_checkpoint.pth"
    if not latest_ckpt.exists():
        return {"ok": False, "reason": "Restored backup does not contain checkpoints/latest_checkpoint.pth", "restored_files": restored}

    # Verify checkpoint loads cleanly on CPU and contains required resume keys
    ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    required_keys = {"epoch", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "rng_states", "best_miou"}
    missing = sorted(required_keys - set(ckpt.keys()))
    if missing:
        return {"ok": False, "reason": f"Restored checkpoint missing keys: {missing}", "restored_files": restored}

    return {
        "ok": True,
        "restored_files": restored,
        "latest_checkpoint": str(latest_ckpt),
        "epoch": int(ckpt["epoch"]),
        "best_miou": float(ckpt["best_miou"]),
    }
