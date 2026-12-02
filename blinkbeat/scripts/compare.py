#!/usr/bin/env python3
"""Paired comparison of BlinkBEAT variants against the BEAT reference.

Reads ``<root>/<experiment>/seed_<s>/fold_<f>/{metrics.json,per_window.csv}``.

Reported, for every candidate vs. the baseline, using only (seed, fold) pairs
present for both:

1. Run level: 5-fold mean HR MAE/RMSE/MAPE/Pearson per seed, then mean +/- std
   over seeds; paired Wilcoxon signed-rank and paired t-test on the
   (seed, fold) MAE differences.
2. Window level: per 60 s test window, |error| averaged over seeds; mean
   difference with a participant-cluster bootstrap 95% CI (windows of the same
   participant are not independent).
3. Blink stratified: the same window-level difference inside blink-fraction
   quartiles (edges from the baseline windows; identical windows for all models).
   BlinkMoE's hypothesis predicts the gain concentrates in the top quartile and
   vanishes for the ``blinkbeat_shuffled`` control.

Example::

    python scripts/compare.py --root outputs --baseline beat_reference \
        --candidates blinkbeat blinkbeat_shuffled blinkbeat_shared_adapter
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel, wilcoxon

METRICS = ("hr_mae_bpm", "hr_rmse_bpm", "hr_mape_percent", "hr_pearson")
RUN_PATTERN = re.compile(r"seed_(\d+)/fold_(\d+)$")


def load_experiment(root: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, windows = [], []
    for metrics_path in sorted((root / name).glob("seed_*/fold_*/metrics.json")):
        match = RUN_PATTERN.search(str(metrics_path.parent))
        if match is None:
            continue
        seed, fold = int(match.group(1)), int(match.group(2))
        payload = json.loads(metrics_path.read_text())
        final = payload["metrics"]["final"]
        runs.append({"seed": seed, "fold": fold, **{key: final[key] for key in METRICS}})
        window_path = metrics_path.parent / "per_window.csv"
        if window_path.is_file():
            frame = pd.read_csv(window_path, dtype={"participant": str})
            frame["seed"], frame["fold"] = seed, fold
            windows.append(frame)
    if not runs:
        raise FileNotFoundError(f"No completed runs under {root / name}")
    return pd.DataFrame(runs), (pd.concat(windows, ignore_index=True) if windows else pd.DataFrame())


def seed_level(runs: pd.DataFrame, folds: int) -> pd.DataFrame:
    complete = runs.groupby("seed").filter(lambda frame: frame["fold"].nunique() == folds)
    return complete.groupby("seed")[list(METRICS)].mean()


def cluster_bootstrap(delta: pd.DataFrame, iterations: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean window delta with participant-resampled 95% CI."""

    groups = [group["delta"].to_numpy() for _, group in delta.groupby(["fold", "participant"])]
    sums = np.array([group.sum() for group in groups])
    counts = np.array([group.size for group in groups])
    estimate = float(sums.sum() / counts.sum())
    draws = rng.integers(0, len(groups), size=(iterations, len(groups)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return estimate, float(low), float(high)


def window_delta(base: pd.DataFrame, cand: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    keys = ["fold", "participant", "window_index"]
    pick = lambda frame: frame[frame["seed"].isin(seeds)].groupby(keys)  # noqa: E731
    base_mean = pick(base).agg(base_err=("abs_error_bpm", "mean"), blink_fraction=("blink_fraction", "mean"),
                               n_base=("seed", "nunique"))
    cand_mean = pick(cand).agg(cand_err=("abs_error_bpm", "mean"), n_cand=("seed", "nunique"))
    merged = base_mean.join(cand_mean, how="inner").reset_index()
    merged = merged[(merged["n_base"] == len(seeds)) & (merged["n_cand"] == len(seeds))]
    merged = merged[np.isfinite(merged["base_err"]) & np.isfinite(merged["cand_err"])]
    merged["delta"] = merged["cand_err"] - merged["base_err"]
    return merged


def format_row(values: pd.Series) -> str:
    return f"{values.mean():.3f} ± {values.std(ddof=1) if len(values) > 1 else float('nan'):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="outputs")
    parser.add_argument("--baseline", default="beat_reference")
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    parser.add_argument("--json", default=None, help="optional path for a machine-readable summary")
    args = parser.parse_args()

    root = Path(args.root)
    rng = np.random.default_rng(args.seed)
    base_runs, base_windows = load_experiment(root, args.baseline)
    report: dict[str, object] = {"baseline": args.baseline, "candidates": {}}

    print(f"## Baseline: {args.baseline}")
    base_seed = seed_level(base_runs, args.folds)
    print(f"complete seeds: {sorted(base_seed.index.tolist())}")
    for metric in METRICS:
        print(f"  {metric:16s} {format_row(base_seed[metric])}  (5-fold mean, mean ± std over seeds)")
    if not base_windows.empty:
        rho = spearmanr(base_windows["blink_fraction"], base_windows["abs_error_bpm"], nan_policy="omit")
        print(f"  Spearman(blink fraction, |error|) = {rho.statistic:+.3f} (p={rho.pvalue:.2g})")

    for name in args.candidates:
        cand_runs, cand_windows = load_experiment(root, name)
        print(f"\n## {name} vs {args.baseline}")
        paired = base_runs.merge(cand_runs, on=["seed", "fold"], suffixes=("_base", "_cand"))
        if paired.empty:
            print("  no common (seed, fold) runs")
            continue
        seeds = sorted(set(paired["seed"]))
        print(f"  paired runs: {len(paired)} (seeds {seeds}, folds {sorted(set(paired['fold']))})")
        cand_seed = seed_level(cand_runs[cand_runs["seed"].isin(seeds)], args.folds)
        common_seeds = sorted(set(cand_seed.index) & set(base_seed.index))
        result: dict[str, object] = {"paired_runs": int(len(paired)), "seeds": seeds}
        for metric in METRICS:
            if common_seeds:
                print(f"  {metric:16s} base {format_row(base_seed.loc[common_seeds, metric])} | "
                      f"cand {format_row(cand_seed.loc[common_seeds, metric])}")
        delta = paired["hr_mae_bpm_cand"] - paired["hr_mae_bpm_base"]
        wins = int((delta < 0).sum())
        stats = {"delta_mae_mean": float(delta.mean()), "delta_mae_std": float(delta.std(ddof=1)) if len(delta) > 1 else None,
                 "wins": wins, "pairs": int(len(delta))}
        if len(delta) >= 5 and np.any(delta != 0):
            stats["wilcoxon_p"] = float(wilcoxon(delta).pvalue)
            stats["paired_t_p"] = float(ttest_rel(paired["hr_mae_bpm_cand"], paired["hr_mae_bpm_base"]).pvalue)
        print(f"  ΔMAE per (seed,fold): {stats['delta_mae_mean']:+.3f} bpm, wins {wins}/{len(delta)}"
              + (f", Wilcoxon p={stats['wilcoxon_p']:.3g}, paired-t p={stats['paired_t_p']:.3g}" if "wilcoxon_p" in stats else
                 "  (need >= 5 pairs for tests)"))
        result["run_level"] = stats

        if not base_windows.empty and not cand_windows.empty:
            merged = window_delta(base_windows, cand_windows, seeds)
            estimate, low, high = cluster_bootstrap(merged, args.bootstrap, rng)
            print(f"  window ΔMAE (mean over seeds): {estimate:+.3f} bpm, participant-bootstrap 95% CI [{low:+.3f}, {high:+.3f}]"
                  f"  ({len(merged)} windows)")
            result["window_level"] = {"delta": estimate, "ci95": [low, high], "windows": int(len(merged))}
            edges = np.quantile(merged["blink_fraction"], [0, 0.25, 0.5, 0.75, 1.0])
            merged["blink_quartile"] = np.clip(np.searchsorted(edges, merged["blink_fraction"], side="right") - 1, 0, 3) + 1
            strata = []
            print("  blink quartile | windows | base MAE | cand MAE | Δ [95% CI]")
            for quartile, group in merged.groupby("blink_quartile"):
                q_est, q_low, q_high = cluster_bootstrap(group, args.bootstrap, rng)
                print(f"  Q{quartile} ({edges[quartile - 1]:.3f}-{edges[quartile]:.3f}) | {len(group):4d} | "
                      f"{group['base_err'].mean():7.3f} | {group['cand_err'].mean():7.3f} | {q_est:+.3f} [{q_low:+.3f}, {q_high:+.3f}]")
                strata.append({"quartile": int(quartile), "windows": int(len(group)), "base_mae": float(group["base_err"].mean()),
                               "cand_mae": float(group["cand_err"].mean()), "delta": q_est, "ci95": [q_low, q_high]})
            result["blink_quartiles"] = {"edges": edges.tolist(), "strata": strata}
        report["candidates"][name] = result

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
