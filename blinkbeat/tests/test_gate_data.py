import unittest

import numpy as np
import torch

from _helpers import TempDirTestCase, write_clips
from blinkbeat.data import (
    BlinkClipDataset,
    blink_path_for,
    blink_source_indices,
    load_blink,
    sattolo_derangement,
    verify_blink_files,
)
from blinkbeat.gate import BlinkGate


class GateTests(unittest.TestCase):
    def test_shapes_and_range(self):
        gate = BlinkGate(hidden=16, layers=3, head="shallow").eval()
        g = gate(torch.rand(3, 128))
        self.assertEqual(g.shape, (3, 128))
        self.assertTrue(bool(((g >= 0) & (g <= 1)).all()))
        self.assertEqual(gate.encoder.receptive_field, 15)

    def test_residual_gate_starts_at_p(self):
        gate = BlinkGate(hidden=16, layers=3, head="shallow", residual=True).eval()
        p = torch.rand(2, 128) * 0.98 + 0.01
        torch.testing.assert_close(gate(p), p, atol=1e-6, rtol=0)


class DerangementTests(unittest.TestCase):
    def test_no_fixed_points_and_deterministic(self):
        for count in (2, 3, 17, 500):
            first = blink_source_indices(count, "shuffled", 1234, "test")
            second = blink_source_indices(count, "shuffled", 1234, "test")
            np.testing.assert_array_equal(first, second)
            self.assertEqual(sorted(first.tolist()), list(range(count)))
            self.assertFalse(np.any(first == np.arange(count)))
        self.assertFalse(np.array_equal(
            blink_source_indices(50, "shuffled", 1234, "train"),
            blink_source_indices(50, "shuffled", 1234, "valid"),
        ))
        np.testing.assert_array_equal(blink_source_indices(7, "real", 0, "x"), np.arange(7))

    def test_sattolo_rejects_single_clip(self):
        with self.assertRaises(ValueError):
            sattolo_derangement(1, np.random.default_rng(0))


class BlinkDatasetTests(TempDirTestCase):
    def test_alignment_and_shuffled_source(self):
        rng = np.random.default_rng(0)
        records = write_clips(self.tmp, "001", 3, rng) + write_clips(self.tmp, "002", 3, rng)
        self.assertEqual(blink_path_for(records[1]).name, "001_label_blink1.npy")
        verify_blink_files(records, "label_blink")
        common = {"split_name": "test", "chunk_length": 128}
        real = BlinkClipDataset(records, False, blink_config={"source": "real"}, **common)
        shuffled = BlinkClipDataset(records, False, blink_config={"source": "shuffled"}, **common)
        for index, record in enumerate(records):
            video, imu, label, blink, participant, chunk = real[index]
            self.assertEqual((participant, chunk), (record.participant, record.chunk_index))
            self.assertEqual(tuple(video.shape), (1, 128, 48, 128))
            np.testing.assert_array_equal(blink.numpy(), np.load(blink_path_for(record)))
            source = records[int(shuffled.blink_source[index])]
            _, _, label_s, blink_s, _, _ = shuffled[index]
            torch.testing.assert_close(label_s, label)  # only p(t) moves
            np.testing.assert_array_equal(blink_s.numpy(), np.load(blink_path_for(source)))
        self.assertEqual(shuffled.audit()["clips_with_foreign_blink"], len(records))

    def test_missing_or_standardized_blink_is_rejected(self):
        rng = np.random.default_rng(1)
        records = write_clips(self.tmp, "003", 2, rng)
        bad = blink_path_for(records[0])
        np.save(bad, np.linspace(-2, 2, 128).astype(np.float32))
        with self.assertRaises(ValueError):
            load_blink(bad, 128)
        bad.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_blink_files(records, "label_blink")


if __name__ == "__main__":
    unittest.main()
