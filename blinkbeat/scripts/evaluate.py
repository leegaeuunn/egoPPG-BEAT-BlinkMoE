#!/usr/bin/env python3
"""Re-evaluate saved weights with per-window rows and blink stratification.

Use it for BEAT weights trained with BEAT's *official* launcher
(``best_model_weights.pt``) so they can enter ``compare.py`` next to BlinkBEAT:

    python scripts/evaluate.py --config configs/beat_reference.yaml --fold 0 --seed 0 \
        --checkpoint /path/to/beat/outputs/beat/fold_0/best_model_weights.pt \
        --output-name beat_official

The split depends on the seed (BEAT's train/valid split), so pass the seed the
weights were trained with. Weights are loaded with ``weights_only=True``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLBACKEND", "Agg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-name", default=None, help="experiment folder name (default: config output_name)")
    args = parser.parse_args()

    import numpy as np
    import torch

    from blinkbeat.compat import verify_beat_sources
    from blinkbeat.data import build_blink_loader, verify_blink_files
    from blinkbeat.evaluation import write_window_csv
    from blinkbeat.model import build_architecture
    from blinkbeat.training import _write_json, evaluate_on_test, fold_output_dir, prepare_config
    from eccvw2.data import build_fold_split, build_participant_records

    beat_pin = verify_beat_sources()
    config = prepare_config(args.config, args.seed)
    os.environ.setdefault("BEAT_EGOPPG_ROOT", config["paths"]["source_root"])
    if args.output_name:
        config["experiment"]["output_name"] = args.output_name
    seed = int(config["experiment"]["seed"])
    output_dir = fold_output_dir(config, args.fold, None)
    if (output_dir / "metrics.json").exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}/metrics.json")
    output_dir.mkdir(parents=True, exist_ok=True)

    records = build_participant_records(
        data_dir=config["paths"]["preprocessed_data"],
        preprocessing_config_path=config["paths"]["preprocessing_config"],
        tasks_to_use=config["data"]["tasks_to_use"],
        chunk_length=int(config["data"]["chunk_length"]),
        downsampling=int(config["data"]["downsampling"]),
    )
    split = build_fold_split(records, fold=args.fold, seed=seed, number_of_folds=int(config["data"]["number_of_folds"]))
    verify_blink_files(split.test_records, config["blink"]["file_tag"])
    test_loader, blink_audit = build_blink_loader(
        split.test_records,
        batch_size=int(config["evaluation"]["batch_size"]),
        augment=False,
        shuffle=False,
        seed=seed,
        num_workers=int(config["evaluation"]["num_workers"]),
        blink_config=config["blink"],
        split_name="test",
        chunk_length=int(config["data"]["chunk_length"]),
    )

    # Architecture only (no ImageNet download); every tensor comes from the checkpoint.
    model = build_architecture(config["model"], frames=int(config["data"]["chunk_length"]))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model = model.to(device)

    results, rows, traces = evaluate_on_test(model, config, split.test_records, test_loader, device)
    write_window_csv(rows, output_dir / "per_window.csv")
    np.savez_compressed(output_dir / "test_traces.npz", **traces)
    _write_json(
        output_dir / "metrics.json",
        {
            "evaluated_checkpoint": str(Path(args.checkpoint).resolve()),
            "experiment": config["experiment"],
            "fold": args.fold,
            "seed": seed,
            "metrics": results["official"],
            "blink_stratified": results["blink_stratified"],
            "diagnostics": results["diagnostics"],
            "blink": blink_audit,
            "split": split.summary(),
            "run": beat_pin,
        },
    )
    final = results["official"]["final"]
    print(f"HR MAE={final['hr_mae_bpm']:.3f} RMSE={final['hr_rmse_bpm']:.3f} r={final['hr_pearson']:.3f} -> {output_dir}")


if __name__ == "__main__":
    main()
