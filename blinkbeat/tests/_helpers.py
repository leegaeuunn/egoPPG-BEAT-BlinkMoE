"""Synthetic fixtures: no dataset, no ImageNet download, no GPU."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml

from blinkbeat.compat import ensure_beat_importable

ensure_beat_importable()

ROOT = Path(__file__).resolve().parents[1]

requires_egoppg = unittest.skipUnless(
    os.environ.get("BEAT_EGOPPG_ROOT"),
    "Set BEAT_EGOPPG_ROOT to an egoPPG checkout (pinned PulseFormer.py) for model tests",
)


def load_config(name: str = "blinkbeat") -> dict:
    with (ROOT / "configs" / f"{name}.yaml").open() as handle:
        return yaml.safe_load(handle)


def fake_imagenet_cache(directory: Path) -> Path:
    """A random ResNet18 state dict standing in for the ImageNet cache file."""

    path = directory / "resnet18-random.pth"
    if not path.exists():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            torch.save(torchvision.models.resnet18(weights=None).state_dict(), path)
    return path


def write_clips(directory: Path, participant: str, count: int, rng: np.random.Generator, start: int = 0):
    """Write {P}_input_et{k}, _input_imu_right{k}, _label_ppg_nose{k}, _label_blink{k}."""

    from eccvw2.data import ClipRecord

    records = []
    time = np.arange(128) / 30.0
    for k in range(start, start + count):
        stem = directory / f"{participant}_input_et{k}.npy"
        np.save(stem, rng.standard_normal((1, 128, 48, 128)).astype(np.float32) * 0.1)
        np.save(directory / f"{participant}_input_imu_right{k}.npy", rng.standard_normal(128).astype(np.float32))
        pulse = np.diff(np.sin(2 * np.pi * 1.2 * np.arange(129) / 30.0 + k)).astype(np.float32)
        np.save(directory / f"{participant}_label_ppg_nose{k}.npy", (pulse - pulse.mean()) / pulse.std())
        blink = (rng.random(128) < 0.1).astype(np.float32) * 0.9 + 0.05 * np.abs(np.sin(time))
        np.save(directory / f"{participant}_label_blink{k}.npy", blink.astype(np.float32))
        records.append(
            ClipRecord(
                video_path=stem,
                imu_path=directory / f"{participant}_input_imu_right{k}.npy",
                label_path=directory / f"{participant}_label_ppg_nose{k}.npy",
                participant=participant,
                chunk_index=k,
                task="video",
            )
        )
    return records


def fast_loss_config(config: dict) -> dict:
    """BEAT loss with MPPL active from the first step (schedule shortened)."""

    loss = copy.deepcopy(config["loss"])
    loss["cpv"]["schedule"] = {"mode": "delayed_linear_ramp", "warmup_epochs": 0, "ramp_epochs": 1}
    return loss


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()  # macOS: /var -> /private/var
        torch.set_num_threads(4)

    def tearDown(self) -> None:
        self._tmp.cleanup()
