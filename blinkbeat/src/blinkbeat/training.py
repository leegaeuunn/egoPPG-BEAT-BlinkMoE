"""Paper-protocol training for BEAT (reference) and BlinkBEAT in one loop.

The optimisation contract is BEAT's ``eccvw2.e2e_training._train_epochs``:
fresh ImageNet-initialised model, Adam 9e-4 + per-batch OneCycleLR, 100
epochs, batch 4, FP32, L = L_wave + 0.1 L_spec + lambda(step) L_MPPL with the
step-level delayed ramp, validation selection by waveform MSE only, strict
reload of the best epoch, official HR evaluation. Only two things are added:
the blink tensor is passed to the model, and gate/expert statistics are logged.
``tests/test_loop_fidelity.py`` checks that, for the BEAT model, this loop and
BEAT's own loop produce bit-identical weights.

Run both models through this module with the same --seed/--fold so that the
participant split, data order, augmentation and initialisation are paired.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

from .compat import ensure_beat_importable, verify_beat_sources

ensure_beat_importable()

from eccvw2.data import build_fold_split, build_participant_records, load_yaml  # noqa: E402
from eccvw2.e2e_training import (  # noqa: E402
    _build_optimizer_and_scheduler,
    _checkpoint_payload,
    _load_resume_checkpoint,
    _strict_load_best,
    _validate_paper_protocol,
)
from eccvw2.losses import LOSS_COMPONENT_KEYS, build_training_loss  # noqa: E402
from eccvw2.training import RUN_ID_PATTERN, _gradient_audit, _json_ready, set_seed  # noqa: E402

from .data import (  # noqa: E402
    build_blink_loader,
    load_real_blink_by_participant,
    resolve_blink_config,
    verify_blink_files,
)
from .evaluation import evaluate_test_set, write_window_csv  # noqa: E402
from .model import (  # noqa: E402
    BlinkBEAT,
    build_paper_model,
    model_forward,
    parameter_audit,
    probe_shapes,
    validate_model_config,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT_ENV = "BLINKBEAT_OUTPUT_ROOT"
LOGGED_COMPONENTS = ("total_loss", "waveform", "spectral", "cpv", "weighted_spectral", "weighted_cpv")


# ------------------------------------------------------------------ helpers
def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _contract_sha256(config: dict[str, Any]) -> str:
    contract = {"model": config["model"], "blink": config.get("blink"), "data": config["data"]}
    return hashlib.sha256(json.dumps(_json_ready(contract), sort_keys=True).encode("utf-8")).hexdigest()


def scheduled_weight(target: float, schedule: dict[str, Any] | None, step: int, steps_per_epoch: int) -> float:
    """BEAT's delayed linear ramp at optimizer-step granularity."""

    if schedule is None:
        return float(target)
    warmup = int(schedule["warmup_epochs"]) * steps_per_epoch
    ramp = int(schedule["ramp_epochs"]) * steps_per_epoch
    if step < warmup:
        return 0.0
    if step < warmup + ramp:
        return float(target) * ((step - warmup + 1) / ramp)
    return float(target)


def component_weights(criterion, step: int, steps_per_epoch: int) -> dict[str, float]:
    resolved = criterion.resolved_config
    toml = resolved["toml"]
    weights = {"toml": scheduled_weight(float(toml["weight"]), toml.get("schedule"), step, steps_per_epoch)}
    for key, name in (("peak_consistency", "peak"), ("ccpd", "ccpd"), ("cpv", "cpv")):
        component = resolved.get(key)
        if component is None or not component["enabled"]:
            weights[name] = 0.0
        else:
            weights[name] = scheduled_weight(float(component["weight"]), component["schedule"], step, steps_per_epoch)
    return weights


class GateMonitor:
    """Gate collapse / usage statistics (BlinkMoE trainer diagnostics)."""

    def __init__(self) -> None:
        self.means: list[float] = []
        self.stds: list[float] = []
        self.correlations: list[float] = []

    @torch.no_grad()
    def update(self, gate: torch.Tensor | None, blink: torch.Tensor) -> None:
        if gate is None:
            return
        g = gate.detach().float().reshape(-1)
        p = blink.detach().float().reshape(-1)
        self.means.append(float(g.mean()))
        self.stds.append(float(g.std()))
        if float(g.std()) > 1e-6 and float(p.std()) > 1e-6:
            self.correlations.append(float(torch.corrcoef(torch.stack([g, p]))[0, 1]))

    def summary(self, prefix: str) -> dict[str, float | None]:
        if not self.means:
            return {}
        return {
            f"{prefix}_gate_mean": float(np.mean(self.means)),
            f"{prefix}_gate_std": float(np.mean(self.stds)),
            f"{prefix}_gate_blink_corr": float(np.mean(self.correlations)) if self.correlations else None,
        }


def validation_breakdown(model, loader, device, criterion) -> tuple[dict[str, float], dict[str, Any]]:
    """BEAT ``validation_loss_breakdown`` + blink input; equal batch averaging."""

    values = {key: [] for key in LOSS_COMPONENT_KEYS}
    monitor = GateMonitor()
    model.eval()
    with torch.inference_mode():
        for video, imu, target, blink, _, _ in tqdm(
            loader, desc="Validation", dynamic_ncols=True, disable=not sys.stderr.isatty()
        ):
            video = video.to(device, non_blocking=True)
            imu = imu.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            blink = blink.to(device, non_blocking=True)
            prediction, gate = model_forward(model, video, imu, blink)
            terms = criterion(prediction, target, imu, peak_weight_override=0.0, ccpd_weight_override=0.0)
            for key in LOSS_COMPONENT_KEYS:
                value = float(terms[key])
                if not np.isfinite(value):
                    raise FloatingPointError(f"Non-finite validation loss component {key}")
                values[key].append(value)
            monitor.update(gate, blink)
    if not values["total_loss"]:
        raise ValueError("Validation loader must contain at least one batch")
    return {key: float(np.mean(items)) for key, items in values.items()}, monitor.summary("validation")


# --------------------------------------------------------------- the loop
def train_epochs(
    *,
    model: torch.nn.Module,
    train_loader,
    valid_loader,
    optimizer,
    scheduler,
    criterion,
    device: torch.device,
    total_epochs: int,
    output_dir: Path,
    config: dict[str, Any],
    start_epoch: int = 0,
    global_step: int = 0,
    best_epoch: int = -1,
    best_validation_loss: float = float("inf"),
) -> dict[str, Any]:
    if start_epoch < 0 or start_epoch > total_epochs:
        raise ValueError(f"Invalid resume epoch {start_epoch}/{total_epochs}")
    criterion = criterion.to(device)
    steps_per_epoch = len(train_loader)
    started = time.time()
    contract = _contract_sha256(config)
    log_path = output_dir / "train_log.jsonl"
    with log_path.open("a" if start_epoch else "w", encoding="utf-8") as log_handle:
        for epoch_index in range(start_epoch, total_epochs):
            model.train()
            components = {key: [] for key in LOGGED_COMPONENTS}
            gradient_norms: list[float] = []
            cpv_weights: list[float] = []
            monitor = GateMonitor()
            epoch_started = time.time()
            progress = tqdm(
                train_loader,
                desc=f"Train epoch {epoch_index + 1}/{total_epochs}",
                dynamic_ncols=True,
                disable=not sys.stderr.isatty(),
            )
            for video, imu, target, blink, _, _ in progress:
                video = video.to(device, non_blocking=True)
                imu = imu.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                blink = blink.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                prediction, gate = model_forward(model, video, imu, blink)
                weights = component_weights(criterion, global_step, steps_per_epoch)
                terms = criterion(
                    prediction,
                    target,
                    imu,
                    toml_weight_override=weights["toml"],
                    peak_weight_override=weights["peak"],
                    ccpd_weight_override=weights["ccpd"],
                    cpv_weight_override=weights["cpv"],
                )
                non_finite = [key for key in LOSS_COMPONENT_KEYS if not bool(torch.isfinite(terms[key]))]
                if non_finite:
                    raise FloatingPointError(
                        f"Non-finite loss components {non_finite} at epoch={epoch_index + 1}, step={global_step + 1}"
                    )
                terms["total_loss"].backward()
                gradient = _gradient_audit(model)
                gradient_norm = float(gradient["gradient_norm"])
                if not bool(gradient["gradient_finite"]) or not np.isfinite(gradient_norm):
                    raise FloatingPointError(
                        f"Non-finite gradient at epoch={epoch_index + 1}, step={global_step + 1}"
                    )
                gradient_norms.append(gradient_norm)
                cpv_weights.append(weights["cpv"])
                optimizer.step()
                scheduler.step()
                global_step += 1
                for key in LOGGED_COMPONENTS:
                    components[key].append(float(terms[key].detach()))
                monitor.update(gate, blink)
                progress.set_postfix(
                    total=f"{components['total_loss'][-1]:.4f}",
                    wave=f"{components['waveform'][-1]:.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

            validation_components, validation_gate = validation_breakdown(model, valid_loader, device, criterion)
            validation_loss = float(validation_components["waveform"])
            if not np.isfinite(validation_loss):
                raise FloatingPointError(f"Non-finite validation loss at epoch={epoch_index + 1}")
            epoch = epoch_index + 1
            improved = validation_loss < best_validation_loss
            if improved:
                best_validation_loss = validation_loss
                best_epoch = epoch
            payload = _checkpoint_payload(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_epoch=best_epoch,
                best_validation_loss=best_validation_loss,
                validation_loss=validation_loss,
                validation_components=validation_components,
                criterion=criterion,
                config=config,
                train_loader=train_loader,
            )
            payload["blinkbeat_contract_sha256"] = contract
            if improved:
                _atomic_save(payload, output_dir / "best_checkpoint.pt")
            _atomic_save(payload, output_dir / "last_checkpoint.pt")

            record = {
                "epoch": epoch,
                "global_step": global_step,
                **{f"train_{key}": float(np.mean(values)) for key, values in components.items()},
                "train_cpv_weight_last": float(cpv_weights[-1]),
                "train_grad_norm": float(np.mean(gradient_norms)),
                "train_grad_norm_max": float(np.max(gradient_norms)),
                **monitor.summary("train"),
                **{f"validation_{key}": validation_components[key] for key in LOGGED_COMPONENTS},
                **validation_gate,
                "selection_metric": "waveform",
                "selection_value": validation_loss,
                "best_epoch": best_epoch,
                "best_validation_waveform": best_validation_loss,
                "best_updated": improved,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_elapsed_seconds": time.time() - epoch_started,
            }
            if isinstance(model, BlinkBEAT):
                record["expert_divergence_percent"] = model.expert_divergence_percent()
            log_handle.write(json.dumps(_json_ready(record), sort_keys=True) + "\n")
            log_handle.flush()
            gate_text = ""
            if "train_gate_mean" in record:
                gate_text = (
                    f" g_mean={record['train_gate_mean']:.3f} corr(g,p)={record['train_gate_blink_corr'] or 0:.3f}"
                    f" expert_div={record['expert_divergence_percent']:.2f}%"
                )
            print(
                f"epoch={epoch}/{total_epochs} train_total={record['train_total_loss']:.6f} "
                f"train_wave={record['train_waveform']:.6f} valid_wave={validation_loss:.6f} "
                f"best_epoch={best_epoch}{gate_text}",
                flush=True,
            )

    if best_epoch < 1 or not (output_dir / "best_checkpoint.pt").is_file():
        raise RuntimeError("Training completed without a best checkpoint")
    return {
        "epochs_completed": total_epochs,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_validation_waveform": best_validation_loss,
        "selection_metric": "waveform",
        "elapsed_seconds_this_process": time.time() - started,
    }


# ------------------------------------------------------------- run a fold
def prepare_config(config_path: str | Path, seed: int | None) -> dict[str, Any]:
    config = load_yaml(Path(config_path).resolve())
    if seed is not None:
        config["experiment"]["seed"] = int(seed)
        config.setdefault("initialization", {})["seed"] = int(seed)
    init_seed = int(config.get("initialization", {}).get("seed", config["experiment"]["seed"]))
    if init_seed != int(config["experiment"]["seed"]):
        raise ValueError("experiment.seed and initialization.seed must be identical (BEAT protocol)")
    output_root = os.environ.get(OUTPUT_ROOT_ENV) or str(PACKAGE_ROOT / "outputs")
    config["paths"]["output_root"] = str(Path(output_root).expanduser().resolve())
    config["blink"] = resolve_blink_config(config.get("blink"))
    config.setdefault("evaluation", {}).setdefault("blink_threshold", 0.5)
    validate_model_config(config["model"])
    _validate_paper_protocol(config)
    if bool(config["training"].get("cross_clip", {}).get("enabled", False)):
        raise ValueError("Cross-clip batches are not part of BEAT and are not supported here")
    return config


def fold_output_dir(config: dict[str, Any], fold: int, run_id: str | None) -> Path:
    root = Path(config["paths"]["output_root"])
    if run_id is not None:
        if not RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(f"Invalid run ID: {run_id!r}")
        root = root / "runs" / run_id
    return (root / config["experiment"]["output_name"] / f"seed_{config['experiment']['seed']}" / f"fold_{fold}").resolve()


def run_fold(
    config_path: str | Path,
    fold: int,
    device_name: str,
    *,
    seed: int | None = None,
    run_id: str | None = None,
    resume: bool = False,
    force: bool = False,
) -> Path:
    if resume and force:
        raise ValueError("--resume and --force are mutually exclusive")
    config_path = Path(config_path).resolve()
    beat_pin = verify_beat_sources()
    config = prepare_config(config_path, seed)
    os.environ.setdefault("BEAT_EGOPPG_ROOT", config["paths"]["source_root"])
    seed = int(config["experiment"]["seed"])
    fold_count = int(config["data"]["number_of_folds"])
    if not 0 <= fold < fold_count:
        raise ValueError(f"fold must be in [0, {fold_count}), got {fold}")
    criterion = build_training_loss(
        config.get("loss"),
        expected_length=int(config["data"]["chunk_length"]),
        evaluation_fs=float(config["evaluation"]["fs"]),
    )

    output_dir = fold_output_dir(config, fold, run_id)
    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    if (output_dir / "metrics.json").is_file():
        print(f"Completed output already exists, skipping: {output_dir}")
        return output_dir
    last_checkpoint = output_dir / "last_checkpoint.pt"
    if resume and not last_checkpoint.is_file():
        raise FileNotFoundError(f"No resumable checkpoint: {last_checkpoint}")
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(f"Partial output exists; use --resume or --force: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now().astimezone()
    set_seed(seed)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    if not resume:
        shutil.copy2(config_path, output_dir / "config_source.yaml")
        with (output_dir / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(_json_ready(config), handle, sort_keys=False)
    run_metadata = {
        "status": "running",
        "started_at": started_at.isoformat(),
        "fold": fold,
        "seed": seed,
        "resumed": resume,
        "device_requested": device_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch.__version__,
        **beat_pin,
    }
    _write_json(output_dir / "run_metadata.json", run_metadata)

    # Same records and participant-disjoint split as BEAT (split depends on seed).
    records = build_participant_records(
        data_dir=config["paths"]["preprocessed_data"],
        preprocessing_config_path=config["paths"]["preprocessing_config"],
        tasks_to_use=config["data"]["tasks_to_use"],
        chunk_length=int(config["data"]["chunk_length"]),
        downsampling=int(config["data"]["downsampling"]),
    )
    split = build_fold_split(records, fold=fold, seed=seed, number_of_folds=fold_count)
    _write_json(output_dir / "split_audit.json", split.summary())
    blink_config = config["blink"]
    chunk_length = int(config["data"]["chunk_length"])
    blink_audit = {
        "files": verify_blink_files(split.train_records + split.valid_records + split.test_records, blink_config["file_tag"])
    }
    loader_kwargs = {"seed": seed, "blink_config": blink_config, "chunk_length": chunk_length}
    train_loader, blink_audit["train"] = build_blink_loader(
        split.train_records,
        batch_size=int(config["training"]["batch_size"]),
        augment=True,
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        split_name="train",
        **loader_kwargs,
    )
    valid_loader, blink_audit["valid"] = build_blink_loader(
        split.valid_records,
        batch_size=int(config["validation"]["batch_size"]),
        augment=False,
        shuffle=False,
        num_workers=int(config["validation"]["num_workers"]),
        split_name="valid",
        **loader_kwargs,
    )
    test_loader, blink_audit["test"] = build_blink_loader(
        split.test_records,
        batch_size=int(config["evaluation"]["batch_size"]),
        augment=False,
        shuffle=False,
        num_workers=int(config["evaluation"]["num_workers"]),
        split_name="test",
        **loader_kwargs,
    )

    initialization = config.get("initialization", {})
    model, init_audit = build_paper_model(
        config["model"],
        frames=chunk_length,
        initialization_seed=seed,
        imagenet_cache_path=initialization.get("imagenet_cache_path"),
    )
    model = model.to(device)
    optimizer, scheduler = _build_optimizer_and_scheduler(model, config["training"], steps_per_epoch=len(train_loader))
    start_epoch, global_step, best_epoch, best_validation_loss = 0, 0, -1, float("inf")
    if resume:
        payload = torch.load(last_checkpoint, map_location="cpu", weights_only=False)
        if payload.get("blinkbeat_contract_sha256") != _contract_sha256(config):
            raise RuntimeError("Resume checkpoint model/blink/data contract differs from the current config")
        del payload
        start_epoch, global_step, best_epoch, best_validation_loss = _load_resume_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            train_loader,
            expected_epochs=int(config["training"]["epochs"]),
            expected_steps_per_epoch=len(train_loader),
            expected_criterion=criterion,
            expected_cross_clip_config=config["training"].get("cross_clip", {"enabled": False}),
        )

    # Shape probe on the validation loader only (as BEAT does): the training
    # loader generator must stay untouched for paired data order.
    video, imu, _, blink, _, _ = next(iter(valid_loader))
    model_audit = {
        "model_class": type(model).__name__,
        "initialization": init_audit,
        "parameters": parameter_audit(model),
        "shapes": probe_shapes(model, video[:1].to(device), imu[:1].to(device), blink[:1].to(device)),
        "blink": blink_audit,
        "training_loss": criterion.resolved_config,
        "training_loss_config_sha256": criterion.config_sha256,
        "contract_sha256": _contract_sha256(config),
        "validation_selection_metric": "waveform",
    }
    _write_json(output_dir / "model_audit.json", model_audit)

    train_summary = train_epochs(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        total_epochs=int(config["training"]["epochs"]),
        output_dir=output_dir,
        config=config,
        start_epoch=start_epoch,
        global_step=global_step,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
    )

    best_payload = _strict_load_best(output_dir / "best_checkpoint.pt", model, expected_criterion=criterion)
    if best_payload.get("blinkbeat_contract_sha256") != _contract_sha256(config):
        raise RuntimeError("Best checkpoint contract differs from the current config")
    _atomic_save(model.state_dict(), output_dir / "best_model_weights.pt")
    results, rows, traces = evaluate_on_test(model, config, split.test_records, test_loader, device)
    write_window_csv(rows, output_dir / "per_window.csv")
    np.savez_compressed(output_dir / "test_traces.npz", **traces)

    completed = {**run_metadata, "status": "completed", "completed_at": datetime.now().astimezone().isoformat()}
    summary = {
        "run": completed,
        "experiment": config["experiment"],
        "fold": fold,
        "seed": seed,
        "selected_best_epoch": int(best_payload["epoch"]),
        "validation_waveform": float(best_payload["best_validation_loss"]),
        "metrics": results["official"],
        "blink_stratified": results["blink_stratified"],
        "diagnostics": results["diagnostics"],
        "training": train_summary,
        "model_audit": model_audit,
        "split": split.summary(),
    }
    _write_json(output_dir / "metrics.json", summary)
    _write_json(output_dir / "run_metadata.json", completed)
    final = results["official"]["final"]
    print(
        f"[{config['experiment']['output_name']} seed={seed} fold={fold}] "
        f"HR MAE={final['hr_mae_bpm']:.3f} RMSE={final['hr_rmse_bpm']:.3f} "
        f"MAPE={final['hr_mape_percent']:.2f}% r={final['hr_pearson']:.3f}",
        flush=True,
    )
    return output_dir


def evaluate_on_test(model, config, test_records, test_loader, device):
    real_blink = load_real_blink_by_participant(
        test_records,
        file_tag=config["blink"]["file_tag"],
        chunk_length=int(config["data"]["chunk_length"]),
        tolerance=float(config["blink"]["range_tolerance"]),
    )
    evaluation = config["evaluation"]
    return evaluate_test_set(
        model,
        test_loader,
        device,
        real_blink,
        source_root=config["paths"]["source_root"],
        fs=int(evaluation["fs"]),
        window_seconds=int(evaluation["window_seconds"]),
        hr_method=evaluation["hr_method"],
        blink_threshold=float(evaluation["blink_threshold"]),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", required=True, type=int)
    parser.add_argument("--seed", type=int, default=None, help="overrides experiment.seed and initialization.seed")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_fold(
        args.config,
        args.fold,
        args.device,
        seed=args.seed,
        run_id=args.run_id,
        resume=args.resume,
        force=args.force,
    )


if __name__ == "__main__":
    main()
