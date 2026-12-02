import copy
import unittest

import torch

from _helpers import TempDirTestCase, fake_imagenet_cache, load_config, requires_egoppg


@requires_egoppg
class BlinkBEATModelTests(TempDirTestCase):
    def _build(self, name: str = "blinkbeat", **moe_overrides):
        from blinkbeat.model import build_paper_model

        config = load_config(name)
        if moe_overrides:
            config["model"]["moe"].update(moe_overrides)
        return build_paper_model(
            config["model"], frames=128, initialization_seed=0,
            imagenet_cache_path=str(fake_imagenet_cache(self.tmp)),
        )

    def _beat(self):
        return self._build("beat_reference")[0]

    def _inputs(self, batch=2):
        generator = torch.Generator().manual_seed(7)
        video = torch.randn(batch, 1, 128, 48, 128, generator=generator) * 0.1
        imu = torch.randn(batch, 128, generator=generator)
        blink = torch.rand(batch, 128, generator=generator)
        return video, imu, blink

    def test_identical_to_beat_at_initialisation(self):
        beat = self._beat().eval()
        video, imu, blink = self._inputs()
        with torch.no_grad():
            reference = beat(video, imu)
        for sharing in ("per_expert", "shared"):
            model, audit = self._build(adapter_sharing=sharing)
            model.eval()
            self.assertTrue(audit["experts_bit_identical_to_beat_at_init"])
            beat_state = beat.state_dict()
            for expert in ("normal", "blink"):
                mapped = model.beat_equivalent_state(expert)
                self.assertEqual(set(mapped), set(beat_state))
                for key, value in beat_state.items():
                    self.assertTrue(torch.equal(mapped[key], value), key)
            with torch.no_grad():
                for p in (blink, torch.zeros_like(blink), torch.ones_like(blink)):
                    out, gate = model(video, imu, p, return_gate=True)
                    self.assertEqual(out.shape, (2, 128))
                    self.assertEqual(gate.shape, (2, 128))
                    torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)

    def test_gate_modes_and_parameter_budget(self):
        from blinkbeat.model import parameter_audit

        beat_params = sum(p.numel() for p in self._beat().parameters())
        model, _ = self._build()
        audit = parameter_audit(model)
        self.assertEqual(audit["beat_equivalent_parameters"], beat_params)
        self.assertEqual(audit["gate_parameters"], 1745)  # BlinkMoE default gate
        self.assertEqual(audit["expert_tail_parameters_each"], 254720)  # as in BlinkMoE docstring
        video, imu, blink = self._inputs(1)
        for mode, expected in (("fixed", torch.full_like(blink, 0.5)), ("direct", blink)):
            gated, _ = self._build(gate={"mode": mode})
            self.assertIsNone(gated.gate)
            with torch.no_grad():
                _, g = gated.eval()(video, imu, blink, return_gate=True)
            torch.testing.assert_close(g, expected)

    def test_training_steps_specialise_experts_and_train_gate(self):
        from eccvw2.losses import batch_global_waveform_mse

        model, _ = self._build()
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=9e-4)
        video, imu, blink = self._inputs()
        target = torch.sin(torch.linspace(0, 25, 128)).repeat(2, 1)
        gate_grad_norms = []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_global_waveform_mse(model(video, imu, blink), target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            gate_grad_norms.append(sum(float(p.grad.abs().sum()) for p in model.gate.parameters() if p.grad is not None))
            optimizer.step()
        # Identical experts -> dL/dg == 0 at step 0; once they diverge the gate learns.
        self.assertEqual(gate_grad_norms[0], 0.0)
        self.assertGreater(gate_grad_norms[-1], 0.0)
        self.assertGreater(model.expert_divergence_percent(), 0.0)

    def test_architecture_reload_is_strict(self):
        from blinkbeat.model import build_architecture

        model, _ = self._build()
        config = load_config("blinkbeat")
        clone = build_architecture(config["model"], frames=128)
        clone.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        video, imu, blink = self._inputs(1)
        with torch.no_grad():
            torch.testing.assert_close(clone.eval()(video, imu, blink), model.eval()(video, imu, blink))


if __name__ == "__main__":
    unittest.main()
