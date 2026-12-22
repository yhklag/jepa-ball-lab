"""第三十四课出题检查。记录顺序、重访参数和读数预算均独立核对。"""
import json
import unittest

import torch

from lesson3 import generator
from lesson27 import instruments
from lesson31_wiring import PAIRS, SHIFT
from lesson33 import REPORT
from lesson34_world import ROUNDS, calibrate, describe, prepare, schedule


class ReturnWorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.s = schedule(32, 340102)

    def test_phase_lengths_and_return_labels(self):
        s = self.s
        self.assertEqual(s["env"].shape, (576, 32))
        for i in range(32):
            env = s["env"][:, i]
            order, lengths = torch.unique_consecutive(env, return_counts=True)
            self.assertEqual(len(order), 36)
            self.assertTrue((lengths >= 12).all() and (lengths <= 20).all())
            self.assertEqual(lengths.reshape(3, 12).sum(1).tolist(), [192]*3)
            for sweep in (order[:12], order[-12:]):
                self.assertEqual(sweep.sort().values.tolist(), list(range(12)))
            self.assertEqual(order[12:24].unique(return_counts=True)[1].tolist(), [3]*4)
            start = lengths.cumsum(0)-lengths
            self.assertTrue(torch.equal(s["age"][:, i], torch.arange(ROUNDS)-start.repeat_interleave(lengths)))
            seen = set()
            for key, t in zip(order.tolist(), start.tolist()):
                self.assertEqual(bool(s["returning"][t, i]), key in seen)
                seen.add(key)

    def test_fixed_parameters_and_direction(self):
        s = self.s
        self.assertTrue(torch.equal(s["kind"], s["env"]//3))
        self.assertTrue(torch.equal(s["direction"].abs(), (s["kind"] == 2).long()))
        self.assertTrue(torch.equal((s["fp"] > 0) & (s["fn"] > 0), s["kind"] == 3))
        for i in range(32):
            self.assertEqual(s["direction"][:, i].unique().tolist(), [-1, 0, 1])
            for key in range(12):
                selected = s["env"][:, i] == key
                for name in ("state", "direction", "fp", "fn"):
                    self.assertEqual(s[name][selected, i].unique().numel(), 1)
            for k in range(4):
                self.assertEqual(s["state"][s["kind"][:, i] == k, i].unique().numel(), 3)
        drift = s["kind"] == 2
        x = s["dx"] * s["direction"]
        self.assertTrue((x[drift & (s["age"] == 0)] == -SHIFT).all())
        self.assertTrue((x[drift & (s["age"].roll(-1, 0) == 0)] == SHIFT).all())
        self.assertTrue((x.diff(dim=0)[drift[1:] & (s["age"][1:] > 0)] > 0).all())

    def test_reversed_pair_and_independent_gate(self):
        s = schedule(32, 340102)
        bits = calibrate(s, generator(34100000+340102))
        for key, pair in enumerate(PAIRS, 3):
            mask = s["env"] == key
            opposite = bits[..., 1:] != bits[..., :1]
            linked = torch.tensor([[g in pair for g in p] for p in PAIRS])[torch.arange(ROUNDS)%3, None]
            self.assertGreater(float(opposite[mask[..., None] & linked].float().mean()), .99)
            self.assertLess(abs(float(opposite[mask[..., None] & ~linked].float().mean())-.5), .05)

    def test_paid_observations(self):
        cal = json.loads(REPORT.read_text("utf8"))["cal"]
        data, tape = prepare(instruments("cpu"), 1, 7, "cpu", cal)
        self.assertEqual(set(data), {"paths", "design", "table", "bits", "hit"})
        self.assertEqual(data["bits"].shape, (ROUNDS, 1, 3))
        self.assertEqual(data["hit"].shape, data["bits"].shape)
        self.assertEqual(data["table"].shape, (ROUNDS, 1, 2, 10, 3))
        self.assertTrue((data["design"].sort(-1).values.diff(dim=-1) > 0).all())
        for t in (tape["age"][:, 0] == 0).nonzero().flatten().tolist():
            self.assertTrue(describe(tape, t, 0))


if __name__ == "__main__":
    unittest.main()
