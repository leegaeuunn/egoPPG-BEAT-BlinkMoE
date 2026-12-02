"""Per-window rows reproduce BEAT's official aggregate on synthetic signals."""

import os
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from blinkbeat.evaluation import blink_stratified_summary, window_records


@unittest.skipUnless(
    os.environ.get("BEAT_EGOPPG_ROOT")
    and (Path(os.environ.get("BEAT_EGOPPG_ROOT", "")) / "evaluation" / "post_process.py").is_file(),
    "Needs the official egoPPG evaluator (BEAT_EGOPPG_ROOT)",
)
class WindowEvaluationTests(unittest.TestCase):
    def test_rows_match_official_aggregate(self):
        from eccvw2.evaluation import evaluate_waveform_store

        rng = np.random.default_rng(0)
        store = {"final": defaultdict(dict), "target": defaultdict(dict)}
        blink = defaultdict(dict)
        gates = defaultdict(dict)
        fs = 30
        for participant, hr in (("001", 72.0), ("002", 95.0)):
            t = np.arange(30 * 128) / fs
            target = np.diff(np.sin(2 * np.pi * hr / 60 * t), append=0.0)
            noisy = np.diff(np.sin(2 * np.pi * (hr + 4) / 60 * t), append=0.0) + 0.05 * rng.standard_normal(t.size)
            p = (rng.random(t.size) < 0.08).astype(np.float32)
            for k in range(30):
                sl = slice(k * 128, (k + 1) * 128)
                store["final"][participant][k] = noisy[sl].astype(np.float32)
                store["target"][participant][k] = target[sl].astype(np.float32)
                blink[participant][k] = p[sl]
                gates[participant][k] = p[sl] * 0.5
        root = os.environ["BEAT_EGOPPG_ROOT"]
        official = evaluate_waveform_store(store, source_root=root, fs=fs, window_seconds=60)["final"]
        rows, traces = window_records(store, gates, blink, source_root=root, fs=fs, window_seconds=60,
                                      hr_method="Peak_Detection", blink_threshold=0.5)
        self.assertEqual(len(rows), official["number_of_hr_windows"])
        summary = blink_stratified_summary(rows)
        self.assertAlmostEqual(summary["mae_from_windows"], official["hr_mae_bpm"], places=9)
        self.assertIn("001/gate", traces)
        self.assertTrue(all(0.0 <= row["blink_fraction"] <= 1.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
