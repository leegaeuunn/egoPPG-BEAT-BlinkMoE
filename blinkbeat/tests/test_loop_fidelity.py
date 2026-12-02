"""BEAT trained through the BlinkBEAT loop == BEAT's official loop, bit for bit.

This is what licenses comparing BlinkBEAT against ``beat_reference`` runs
produced by this repository instead of by BEAT's own launcher.
"""

import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from _helpers import TempDirTestCase, fake_imagenet_cache, fast_loss_config, load_config, requires_egoppg, write_clips


@requires_egoppg
class LoopFidelityTests(TempDirTestCase):
    def _setup(self, config_name: str):
        from eccvw2.base import build_fresh_paper_model  # noqa: F401
        from eccvw2.e2e_training import _build_optimizer_and_scheduler
        from eccvw2.losses import build_training_loss
        from eccvw2.training import set_seed

        from blinkbeat.model import build_paper_model

        config = load_config(config_name)
        config["training"]["epochs"] = 1
        config["loss"] = fast_loss_config(config)
        set_seed(0)
        model, _ = build_paper_model(
            config["model"], frames=128, initialization_seed=0,
            imagenet_cache_path=str(fake_imagenet_cache(self.tmp)),
        )
        criterion = build_training_loss(config["loss"], expected_length=128, evaluation_fs=30)
        return config, model, criterion, _build_optimizer_and_scheduler

    def _records(self):
        rng = np.random.default_rng(0)
        data = self.tmp / "clips"
        data.mkdir(exist_ok=True)
        train = write_clips(data, "001", 2, rng) + write_clips(data, "002", 2, rng)
        valid = write_clips(data, "003", 2, rng)
        return train, valid

    def test_beat_reference_matches_official_loop(self):
        from eccvw2.data import build_loader
        from eccvw2.e2e_training import _train_epochs

        from blinkbeat.data import build_blink_loader
        from blinkbeat.training import train_epochs

        train, valid = self._records()

        # Official BEAT loop.
        config, official, criterion, build_opt = self._setup("beat_reference")
        loaders = [build_loader(records, batch_size=2, augment=augment, shuffle=augment, seed=0, num_workers=0)
                   for records, augment in ((train, True), (valid, False))]
        optimizer, scheduler = build_opt(official, config["training"], steps_per_epoch=len(loaders[0]))
        official_dir = self.tmp / "official"
        official_dir.mkdir()
        with patch("eccvw2.e2e_training.WORKSPACE_ROOT", self.tmp):
            official_summary = _train_epochs(
                model=official, train_loader=loaders[0], valid_loader=loaders[1], optimizer=optimizer,
                scheduler=scheduler, device=torch.device("cpu"), total_epochs=1, output_dir=official_dir,
                config=config, criterion=criterion,
            )

        # BlinkBEAT loop, same model family.
        config, ours, criterion, build_opt = self._setup("beat_reference")
        common = {"blink_config": config["blink"], "chunk_length": 128, "seed": 0, "num_workers": 0}
        train_loader, _ = build_blink_loader(train, batch_size=2, augment=True, shuffle=True, split_name="train", **common)
        valid_loader, _ = build_blink_loader(valid, batch_size=2, augment=False, shuffle=False, split_name="valid", **common)
        optimizer, scheduler = build_opt(ours, config["training"], steps_per_epoch=len(train_loader))
        our_dir = self.tmp / "ours"
        our_dir.mkdir()
        our_summary = train_epochs(
            model=ours, train_loader=train_loader, valid_loader=valid_loader, optimizer=optimizer,
            scheduler=scheduler, criterion=criterion, device=torch.device("cpu"), total_epochs=1,
            output_dir=our_dir, config=config,
        )

        official_state, our_state = official.state_dict(), ours.state_dict()
        self.assertEqual(set(official_state), set(our_state))
        for key in official_state:
            self.assertTrue(torch.equal(official_state[key], our_state[key]), f"weights differ: {key}")
        self.assertEqual(official_summary["best_validation_main_waveform_mse"], our_summary["best_validation_waveform"])
        official_log = json.loads((official_dir / "train_log.jsonl").read_text().splitlines()[-1])
        our_log = json.loads((our_dir / "train_log.jsonl").read_text().splitlines()[-1])
        self.assertEqual(official_log["train_total_loss"], our_log["train_total_loss"])
        self.assertEqual(official_log["train_cpv"], our_log["train_cpv"])
        self.assertGreater(our_log["train_cpv_weight_last"], 0.0)  # MPPL was active

    def test_blinkbeat_epoch_runs_and_logs_gate(self):
        from blinkbeat.data import build_blink_loader
        from blinkbeat.training import train_epochs

        train, valid = self._records()
        config, model, criterion, build_opt = self._setup("blinkbeat")
        common = {"blink_config": config["blink"], "chunk_length": 128, "seed": 0, "num_workers": 0}
        train_loader, _ = build_blink_loader(train, batch_size=2, augment=True, shuffle=True, split_name="train", **common)
        valid_loader, _ = build_blink_loader(valid, batch_size=2, augment=False, shuffle=False, split_name="valid", **common)
        optimizer, scheduler = build_opt(model, config["training"], steps_per_epoch=len(train_loader))
        output = self.tmp / "blinkbeat"
        output.mkdir()
        train_epochs(model=model, train_loader=train_loader, valid_loader=valid_loader, optimizer=optimizer,
                     scheduler=scheduler, criterion=criterion, device=torch.device("cpu"), total_epochs=1,
                     output_dir=output, config=config)
        record = json.loads((output / "train_log.jsonl").read_text().splitlines()[-1])
        for key in ("train_gate_mean", "validation_gate_mean", "expert_divergence_percent"):
            self.assertIn(key, record)
        self.assertGreater(record["expert_divergence_percent"], 0.0)
        payload = torch.load(output / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        self.assertEqual(payload["protocol"], "paper_e2e_100epoch")
        self.assertIn("blinkbeat_contract_sha256", payload)


if __name__ == "__main__":
    unittest.main()
