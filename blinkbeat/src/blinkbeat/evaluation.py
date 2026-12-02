"""Official BEAT/egoPPG HR metrics plus paired, blink-stratified window records.

Aggregate metrics come from BEAT's ``evaluate_waveform_store`` unchanged, so
numbers are directly comparable with BEAT tables. In addition every 60 s test
window is written as one row (identical windows for every model of the same
fold), which enables paired statistics and the blink-stratified analysis that
motivates BlinkMoE.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

from .compat import ensure_beat_importable

ensure_beat_importable()

from eccvw2.evaluation import _official_metric_function, evaluate_waveform_store  # noqa: E402

from .model import model_forward  # noqa: E402

WINDOW_FIELDS = (
    "participant",
    "window_index",
    "start_sample",
    "gt_hr_bpm",
    "pred_hr_bpm",
    "abs_error_bpm",
    "blink_fraction",
    "blink_mean",
    "gate_mean",
    "gate_blink_corr",
)


def collect_outputs(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[dict, dict, dict[str, Any]]:
    """Return ({final,target}[participant][chunk], gate[participant][chunk], diagnostics)."""

    store: dict[str, dict[str, dict[int, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
    gates: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    model.eval()
    all_finite = True
    count = 0
    with torch.inference_mode():
        for video, imu, target, blink, participants, chunk_indices in tqdm(
            loader, desc="Test", dynamic_ncols=True, disable=not sys.stderr.isatty()
        ):
            prediction, gate = model_forward(
                model,
                video.to(device, non_blocking=True),
                imu.to(device, non_blocking=True),
                blink.to(device, non_blocking=True),
            )
            all_finite = all_finite and bool(torch.isfinite(prediction).all())
            count += prediction.shape[0]
            for sample, (participant, chunk) in enumerate(zip(participants, chunk_indices.tolist())):
                store["final"][participant][int(chunk)] = prediction[sample].detach().cpu().float().numpy()
                store["target"][participant][int(chunk)] = target[sample].detach().cpu().float().numpy()
                if gate is not None:
                    gates[participant][int(chunk)] = gate[sample].detach().cpu().float().numpy()
    return store, gates, {"forward_finite": all_finite, "evaluated_clips": count}


def _concat(chunks: dict[int, np.ndarray], order: list[int]) -> np.ndarray:
    return np.concatenate([chunks[index] for index in order])


def window_records(
    store: dict,
    gates: dict,
    real_blink: dict[str, dict[int, np.ndarray]],
    *,
    source_root: str | Path,
    fs: int,
    window_seconds: int,
    hr_method: str,
    blink_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Per-window HR with the official evaluator and the same windowing as BEAT."""

    official = _official_metric_function(source_root)
    window = int(fs) * int(window_seconds)
    rows: list[dict[str, Any]] = []
    traces: dict[str, np.ndarray] = {}
    for participant in sorted(store["final"]):
        order = sorted(store["final"][participant])
        missing = [chunk for chunk in order if chunk not in real_blink.get(participant, {})]
        if missing:
            raise KeyError(f"Real blink chunks missing for {participant}: {missing[:5]}")
        prediction = _concat(store["final"][participant], order)
        target = _concat(store["target"][participant], order)
        blink = _concat(real_blink[participant], order)
        gate = _concat(gates[participant], order) if participant in gates else None
        traces[f"{participant}/prediction"] = prediction
        traces[f"{participant}/target"] = target
        traces[f"{participant}/blink"] = blink
        if gate is not None:
            traces[f"{participant}/gate"] = gate
        for window_index, start in enumerate(range(0, len(prediction), window)):
            stop = start + window
            if stop > len(prediction):
                continue
            gt_hr, pred_hr, _, _, _ = official(prediction[start:stop], target[start:stop], hr_method, True, fs)
            p = blink[start:stop]
            row = {
                "participant": participant,
                "window_index": window_index,
                "start_sample": start,
                "gt_hr_bpm": float(gt_hr),
                "pred_hr_bpm": float(pred_hr),
                "abs_error_bpm": float(abs(float(pred_hr) - float(gt_hr))),
                "blink_fraction": float((p >= blink_threshold).mean()),
                "blink_mean": float(p.mean()),
                "gate_mean": float("nan"),
                "gate_blink_corr": float("nan"),
            }
            if gate is not None:
                g = gate[start:stop]
                row["gate_mean"] = float(g.mean())
                if g.std() > 1e-8 and p.std() > 1e-8:
                    row["gate_blink_corr"] = float(np.corrcoef(g, p)[0, 1])
            rows.append(row)
    return rows, traces


def blink_stratified_summary(rows: list[dict[str, Any]], quantiles: int = 4) -> dict[str, Any]:
    errors = np.asarray([row["abs_error_bpm"] for row in rows], dtype=np.float64)
    blink = np.asarray([row["blink_fraction"] for row in rows], dtype=np.float64)
    valid = np.isfinite(errors) & np.isfinite(blink)
    errors, blink = errors[valid], blink[valid]
    summary: dict[str, Any] = {"windows": int(valid.sum()), "mae_from_windows": float(errors.mean()) if errors.size else None}
    if errors.size < quantiles * 2:
        return summary
    rho = spearmanr(blink, errors)
    summary["spearman_blink_vs_abs_error"] = {"rho": float(rho.statistic), "p_value": float(rho.pvalue)}
    edges = np.quantile(blink, np.linspace(0, 1, quantiles + 1))
    bins = np.clip(np.searchsorted(edges, blink, side="right") - 1, 0, quantiles - 1)
    summary["blink_quantile_edges"] = edges.tolist()
    summary["mae_by_blink_quantile"] = [
        {"quantile": q + 1, "windows": int((bins == q).sum()), "mae": float(errors[bins == q].mean()) if (bins == q).any() else None}
        for q in range(quantiles)
    ]
    return summary


def evaluate_test_set(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    real_blink: dict[str, dict[int, np.ndarray]],
    *,
    source_root: str | Path,
    fs: int,
    window_seconds: int,
    hr_method: str,
    blink_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray]]:
    store, gates, diagnostics = collect_outputs(model, loader, device)
    official_metrics = evaluate_waveform_store(
        {"final": store["final"], "target": store["target"]},
        source_root=source_root,
        fs=fs,
        window_seconds=window_seconds,
        hr_method=hr_method,
    )
    rows, traces = window_records(
        store,
        gates,
        real_blink,
        source_root=source_root,
        fs=fs,
        window_seconds=window_seconds,
        hr_method=hr_method,
        blink_threshold=blink_threshold,
    )
    stratified = blink_stratified_summary(rows)
    official_mae = official_metrics["final"]["hr_mae_bpm"]
    if stratified["mae_from_windows"] is not None and not np.isclose(
        stratified["mae_from_windows"], official_mae, rtol=0, atol=1e-6
    ):
        raise RuntimeError(
            f"Window rows disagree with the official aggregate: {stratified['mae_from_windows']} vs {official_mae}"
        )
    return {"official": official_metrics, "blink_stratified": stratified, "diagnostics": diagnostics}, rows, traces


def write_window_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
