"""
Verification tests for Experiment 05 preparation:
1. Defect-focused 640x640 cropping (alignment, 19-channel integrity, small-image padding).
2. Deterministic stratified internal train/dev split (disjointness & repeatability).
3. External checkpoint backup, simulated session wipe, recovery, and --resume continuation.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import build_internal_train_dev_split, defect_focused_crop
from src.data.mask_converter import DACL10K_CLASSES
from src.segmentation.checkpoint_backup import (
    check_backup_destination_ready,
    restore_experiment_backup,
)

DATASET_ROOT = Path("/Users/kundankumar/Downloads/dacl10k_v2_devphase")


class TestExp05Preparation(unittest.TestCase):
    def test_defect_focused_crop_alignment_and_integrity(self):
        h, w, c = 1200, 1600, len(DACL10K_CLASSES)
        img = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w, c), dtype=np.uint8)

        crack_idx = DACL10K_CLASSES.index("Crack")
        img[950:953, 1300:1303] = [255, 128, 64]
        mask[950:953, 1300:1303, crack_idx] = 1

        crop_img, crop_mask, info = defect_focused_crop(
            img,
            mask,
            target_size=(640, 640),
            target_classes=["Crack"],
            class_names=DACL10K_CLASSES,
            defect_crop_prob=1.0,
        )

        self.assertEqual(crop_img.shape, (640, 640, 3))
        self.assertEqual(crop_mask.shape, (640, 640, 19))
        self.assertTrue(set(np.unique(crop_mask)).issubset({0, 1}))
        self.assertEqual(info["crop_mode_used"], "defect_focused")
        self.assertEqual(info["anchor_class"], "Crack")
        self.assertEqual(int(crop_mask[:, :, crack_idx].sum()), 9)

        mask_ys, mask_xs = np.where(crop_mask[:, :, crack_idx] == 1)
        self.assertTrue(np.all(crop_img[mask_ys, mask_xs] == np.array([255, 128, 64], dtype=np.uint8)))

    def test_defect_focused_crop_small_image_padding(self):
        img = np.full((400, 500, 3), 200, dtype=np.uint8)
        mask = np.zeros((400, 500, len(DACL10K_CLASSES)), dtype=np.uint8)
        mask[100:120, 200:220, 0] = 1

        crop_img, crop_mask, info = defect_focused_crop(
            img,
            mask,
            target_size=(640, 640),
            target_classes=["ACrack"],
            class_names=DACL10K_CLASSES,
            defect_crop_prob=1.0,
        )
        self.assertEqual(crop_img.shape, (640, 640, 3))
        self.assertEqual(crop_mask.shape, (640, 640, 19))
        self.assertEqual(int(crop_mask[:, :, 0].sum()), 400)
        self.assertEqual(info["pad_top"], 120)
        self.assertEqual(info["pad_bottom"], 120)

    @unittest.skipUnless(DATASET_ROOT.exists(), "Local DACL10K-v2 dataset not present")
    def test_internal_train_dev_split_disjoint_and_deterministic(self):
        tr1, dev1 = build_internal_train_dev_split(DATASET_ROOT, dev_fraction=0.15, seed=42)
        tr2, dev2 = build_internal_train_dev_split(DATASET_ROOT, dev_fraction=0.15, seed=42)

        self.assertEqual(tr1, tr2)
        self.assertEqual(dev1, dev2)
        self.assertEqual(len(set(tr1) & set(dev1)), 0)
        self.assertEqual(len(tr1) + len(dev1), 6935)
        self.assertTrue(1000 <= len(dev1) <= 1060)

    def test_kaggle_backup_preflight_reports_missing_credentials(self):
        old_user = os.environ.pop("KAGGLE_USERNAME", None)
        old_key = os.environ.pop("KAGGLE_KEY", None)
        try:
            status = check_backup_destination_ready({
                "enabled": True,
                "backend": "kaggle_dataset",
                "dataset_slug": "edkundan/bridge-ai-exp05-checkpoints",
            })
            self.assertFalse(status["ready"])
            self.assertTrue(len(status.get("reason", "")) > 0)
        finally:
            if old_user is not None:
                os.environ["KAGGLE_USERNAME"] = old_user
            if old_key is not None:
                os.environ["KAGGLE_KEY"] = old_key

    @unittest.skipUnless(DATASET_ROOT.exists(), "Local DACL10K-v2 dataset not present")
    def test_exp05_backup_recovery_and_resume_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            exp_dir = tmp_path / "exp_05_smoke"
            mirror_dir = tmp_path / "external_backup_mirror"
            cfg_path = tmp_path / "exp_05_smoke.yaml"

            cfg = {
                "dataset": {
                    "name": "DACL10K-v2",
                    "root_dir": str(DATASET_ROOT),
                    "split_cfg": {"mode": "internal_dev", "dev_fraction": 0.15, "seed": 42},
                    "crop_cfg": {
                        "mode": "defect_focused_crop",
                        "defect_crop_prob": 0.75,
                        "target_classes": ["Crack", "Cavity", "ExposedRebars", "Spalling", "Rockpocket", "WConccor"],
                    },
                },
                "model": {
                    "architecture": "DeepLabV3Plus",
                    "encoder_name": "resnet34",
                    "encoder_weights": None,
                    "in_channels": 3,
                    "num_classes": 19,
                },
                "loss": {"type": "combined_bce_dice", "bce_weight": 1.0, "dice_weight": 1.0, "use_pos_weight": False},
                "sampling": {"enabled": False},
                "training": {
                    "image_size": [640, 640],
                    "batch_size": 2,
                    "grad_accum_steps": 2,
                    "num_workers": 0,
                    "epochs": 1,
                    "learning_rate": 0.0003,
                    "weight_decay": 0.0001,
                    "optimizer": "AdamW",
                    "scheduler": "cosine",
                    "gradient_clip": 1.0,
                    "amp": False,
                    "seed": 42,
                    "device": "cpu",
                    "threshold": 0.5,
                    "best_metric": "val_miou",
                },
                "external_backup": {
                    "enabled": True,
                    "backend": "local_mirror",
                    "mirror_dir": str(mirror_dir),
                },
                "experiment": {"name": "exp_05_smoke", "output_dir": str(exp_dir)},
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

            subprocess.run(
                [
                    sys.executable, "-m", "src.segmentation.train",
                    "--config", str(cfg_path),
                    "--epochs", "1",
                    "--max-train-samples", "4",
                    "--max-val-samples", "4",
                ],
                cwd=str(REPO_ROOT),
                check=True,
            )
            self.assertTrue((mirror_dir / "checkpoints" / "latest_checkpoint.pth").exists())
            self.assertTrue((mirror_dir / "training_history.json").exists())

            shutil.rmtree(exp_dir)
            self.assertFalse(exp_dir.exists())
            restore_res = restore_experiment_backup(exp_dir, cfg["external_backup"])
            self.assertTrue(restore_res["ok"])
            self.assertEqual(restore_res["epoch"], 1)

            subprocess.run(
                [
                    sys.executable, "-m", "src.segmentation.train",
                    "--config", str(cfg_path),
                    "--resume", str(exp_dir / "checkpoints" / "latest_checkpoint.pth"),
                    "--epochs", "2",
                    "--max-train-samples", "4",
                    "--max-val-samples", "4",
                ],
                cwd=str(REPO_ROOT),
                check=True,
            )
            resumed_ckpt = torch.load(exp_dir / "checkpoints" / "latest_checkpoint.pth", map_location="cpu", weights_only=False)
            self.assertEqual(int(resumed_ckpt["epoch"]), 2)


if __name__ == "__main__":
    unittest.main()
