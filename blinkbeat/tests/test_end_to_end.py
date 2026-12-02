"""run_fold -> scripts/evaluate.py -> scripts/compare.py on 25 synthetic participants.

Slow on CPU (~2 min). Training is shortened to one epoch in-process only; the
config on disk keeps the full BEAT protocol so the evaluate CLI validates it.
"""

import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from _helpers import ROOT, TempDirTestCase, fake_imagenet_cache, load_config, requires_egoppg, write_clips


@requires_egoppg
@unittest.skipUnless(os.environ.get("BLINKBEAT_SLOW_TESTS") == "1", "Set BLINKBEAT_SLOW_TESTS=1")
class EndToEndTests(TempDirTestCase):
    def test_train_evaluate_compare(self):
        import blinkbeat.training as training

        rng = np.random.default_rng(0)
        data = self.tmp / "clips"
        data.mkdir()
        task_times = {}
        for index in range(1, 26):
            participant = f"{index:03d}"
            chunks = 15 if index <= 5 else 1  # fold 0 tests on 001-005: one 60 s window each
            write_clips(data, participant, chunks, rng)
            task_times[participant] = {"video": [0, 128 * chunks - 1]}
        preprocessing = self.tmp / "preprocessing.yml"
        preprocessing.write_text(yaml.safe_dump({"task_times": task_times, "exclusion_list": {"video": []}}))

        config = load_config("blinkbeat")
        config["data"]["tasks_to_use"] = ["video"]
        config["initialization"]["imagenet_cache_path"] = str(fake_imagenet_cache(self.tmp))
        for section in ("training", "validation", "evaluation"):
            config[section]["num_workers"] = 0
        config_path = self.tmp / "blinkbeat.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        outputs = self.tmp / "outputs"
        env = {
            "BEAT_DATA_ROOT": str(data),
            "BEAT_PREPROCESSING_CONFIG": str(preprocessing),
            "BLINKBEAT_OUTPUT_ROOT": str(outputs),
        }
        original_prepare = training.prepare_config

        def one_epoch(path, seed):
            resolved = original_prepare(path, seed)
            resolved["training"]["epochs"] = 1
            return resolved

        with patch.dict(os.environ, env), patch.object(training, "prepare_config", side_effect=one_epoch):
            run_dir = training.run_fold(config_path, 0, "cpu", seed=0)

        metrics = json.loads((run_dir / "metrics.json").read_text())
        self.assertEqual(metrics["split"]["test_participants"], ["001", "002", "003", "004", "005"])
        self.assertEqual(metrics["metrics"]["final"]["number_of_hr_windows"], 5)
        self.assertTrue(metrics["model_audit"]["initialization"]["experts_bit_identical_to_beat_at_init"])
        self.assertEqual(metrics["model_audit"]["shapes"]["bottleneck_shape"], [1, 64, 32, 3, 8])
        for name in ("per_window.csv", "test_traces.npz", "best_model_weights.pt", "train_log.jsonl"):
            self.assertTrue((run_dir / name).is_file(), name)

        child_env = {**os.environ, **env, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--config", str(config_path), "--fold", "0",
             "--seed", "0", "--device", "cpu", "--checkpoint", str(run_dir / "best_model_weights.pt"),
             "--output-name", "reevaluated"],
            check=True, env=child_env, cwd=ROOT,
        )
        report = self.tmp / "compare.json"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "compare.py"), "--root", str(outputs), "--baseline", "reevaluated",
             "--candidates", "blinkbeat", "--folds", "1", "--bootstrap", "200", "--json", str(report)],
            check=True, env=child_env, cwd=ROOT,
        )
        result = json.loads(report.read_text())["candidates"]["blinkbeat"]
        self.assertEqual(result["run_level"]["delta_mae_mean"], 0.0)
        self.assertEqual(result["window_level"]["delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
