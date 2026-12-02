"""Blink-aware loaders that reuse BEAT's records, split and augmentation.

The per-frame blink probability chunks are produced by egoPPG-BlinkMoE
(``blink/build_label_blink.py``) next to the official clips::

    {P}_input_et{k}.npy   <->   {P}_label_blink{k}.npy   (same k = same frames)

The dataset subclasses BEAT's ``EgoPPGClipDataset``: video, IMU, label, the
spatial augmentation and its RNG consumption are untouched, so a BEAT model
trained through these loaders sees exactly the batches of the official BEAT run.

``blink.source = shuffled`` is the alignment control. Each clip receives the
p(t) of another clip of the same split through a fixed random derangement
(Sattolo cycle). The p(t) distribution, temporal structure and blink rate are
kept; only the correspondence with the video is broken. Unlike shifting within
a batch, it is also applied at test time (where batch size is 1).
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .compat import ensure_beat_importable

ensure_beat_importable()

from eccvw2.data import ClipRecord, EgoPPGClipDataset, seed_worker  # noqa: E402

BLINK_SOURCES = ("real", "shuffled")
DEFAULT_BLINK = {
    "source": "real",
    "file_tag": "label_blink",
    "shuffle_seed": 1234,
    "range_tolerance": 1.0e-4,
}


def resolve_blink_config(config: dict[str, Any] | None) -> dict[str, Any]:
    resolved = {**DEFAULT_BLINK, **(config or {})}
    unknown = sorted(set(resolved) - set(DEFAULT_BLINK))
    if unknown:
        raise ValueError(f"Unknown blink keys: {unknown}")
    if resolved["source"] not in BLINK_SOURCES:
        raise ValueError(f"blink.source must be one of {BLINK_SOURCES}")
    return resolved


def blink_path_for(record: ClipRecord, file_tag: str = "label_blink") -> Path:
    name = record.video_path.name
    if "_input_et" not in name:
        raise ValueError(f"Unexpected eye clip filename: {name}")
    return record.video_path.with_name(name.replace("_input_et", f"_{file_tag}", 1))


def load_blink(path: Path, length: int, tolerance: float = 1.0e-4) -> np.ndarray:
    values = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
    if values.shape != (length,):
        raise ValueError(f"Blink chunk {path} has shape {values.shape}, expected ({length},)")
    if not np.isfinite(values).all():
        raise ValueError(f"Blink chunk {path} contains non-finite values")
    if values.min() < -tolerance or values.max() > 1.0 + tolerance:
        raise ValueError(
            f"Blink chunk {path} is outside [0,1] ({values.min():.4f}, {values.max():.4f}); "
            "build_label_blink.py must store raw probabilities, not standardized values"
        )
    return np.clip(values, 0.0, 1.0)


def verify_blink_files(records: Sequence[ClipRecord], file_tag: str) -> dict[str, Any]:
    missing = [str(blink_path_for(record, file_tag)) for record in records
               if not blink_path_for(record, file_tag).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} blink chunks are missing (first: {missing[:3]}). Run "
            "egoPPG-BlinkMoE blink/build_label_blink.py into the BEAT_DATA_ROOT clip directory."
        )
    return {"blink_file_tag": file_tag, "blink_files_verified": len(records)}


def sattolo_derangement(count: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random single-cycle permutation: no index maps to itself."""

    if count < 2:
        raise ValueError("A derangement needs at least two clips")
    permutation = np.arange(count)
    for index in range(count - 1, 0, -1):
        swap = int(rng.integers(0, index))
        permutation[index], permutation[swap] = permutation[swap], permutation[index]
    return permutation


def blink_source_indices(count: int, source: str, seed: int, split_name: str) -> np.ndarray:
    if source == "real":
        return np.arange(count)
    rng = np.random.default_rng([int(seed), zlib.crc32(split_name.encode("utf-8"))])
    return sattolo_derangement(count, rng)


class BlinkClipDataset(EgoPPGClipDataset):
    """BEAT clip dataset + p(t). Items: (video, imu, label, blink, participant, chunk)."""

    def __init__(
        self,
        records: Sequence[ClipRecord],
        augment: bool,
        *,
        blink_config: dict[str, Any],
        split_name: str,
        chunk_length: int,
    ) -> None:
        super().__init__(records=records, augment=augment)
        self.blink_config = resolve_blink_config(blink_config)
        self.chunk_length = int(chunk_length)
        self.blink_paths = tuple(blink_path_for(record, self.blink_config["file_tag"]) for record in self.records)
        self.blink_source = blink_source_indices(
            len(self.records),
            self.blink_config["source"],
            int(self.blink_config["shuffle_seed"]),
            split_name,
        )

    def __getitem__(self, index: int):
        video, imu, label, participant, chunk_index = super().__getitem__(index)
        blink = load_blink(
            self.blink_paths[int(self.blink_source[index])],
            self.chunk_length,
            float(self.blink_config["range_tolerance"]),
        )
        return video, imu, label, torch.from_numpy(blink), participant, chunk_index

    def audit(self) -> dict[str, Any]:
        moved = int((self.blink_source != np.arange(len(self.records))).sum())
        cross_participant = int(
            sum(
                self.records[int(source)].participant != record.participant
                for record, source in zip(self.records, self.blink_source)
            )
        )
        return {
            "blink_source": self.blink_config["source"],
            "clips": len(self.records),
            "clips_with_foreign_blink": moved,
            "clips_with_other_participant_blink": cross_participant,
        }


def build_blink_loader(
    records: Sequence[ClipRecord],
    *,
    batch_size: int,
    augment: bool,
    shuffle: bool,
    seed: int,
    num_workers: int,
    blink_config: dict[str, Any],
    split_name: str,
    chunk_length: int,
) -> tuple[DataLoader, dict[str, Any]]:
    """Same DataLoader arguments and generator seeding as ``eccvw2.data.build_loader``."""

    generator = torch.Generator()
    generator.manual_seed(seed)
    dataset = BlinkClipDataset(
        records,
        augment,
        blink_config=blink_config,
        split_name=split_name,
        chunk_length=chunk_length,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    return loader, dataset.audit()


def load_real_blink_by_participant(
    records: Sequence[ClipRecord],
    *,
    file_tag: str,
    chunk_length: int,
    tolerance: float = 1.0e-4,
) -> dict[str, dict[int, np.ndarray]]:
    """Always the *true* p(t), used to stratify test windows (also for controls)."""

    store: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for record in records:
        store[record.participant][record.chunk_index] = load_blink(
            blink_path_for(record, file_tag), chunk_length, tolerance
        )
    return store
