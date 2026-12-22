"""第二十八课。结构性歧义、实验隔离、成本和独立 GPU 复算。"""
import json
import os
import unittest

import torch

import lesson28 as lab
import lesson28_train as train
from lesson28_world import DESIGNS, NOVEL, scenes


class Lesson28Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads((lab.RUNS / "lesson28.json").read_text("utf8"))
        cls.saved = torch.load(lab.WEIGHTS, weights_only=True, map_location="cpu")
        cls.net = lab.Gate().eval().requires_grad_(False)
        cls.net.load_state_dict(cls.saved["gate"])
        cls.visible, cls.exam = scenes(lab.instruments("cpu"), 16, 102, "cpu")

    def test_external_anchor_only(self):
        self.assertIsNone(lab.screen(False, False))
        self.assertEqual(lab.screen(False, True), 2)
        self.assertEqual(lab.screen(True, False), 0)
        self.assertEqual(lab.screen(True, True), 0)
        cases = train.revisit()
        self.assertEqual([c["cost"] for c in cases], [4, 4, 1])
        self.assertEqual([c["found"] for c in cases], [False, False, True])
        self.assertEqual(cases, self.report["revisit"])

    def test_twins_move_but_relative_motion_does_not(self):
        physical = self.exam["physical"]
        shift = physical[:, 1] - physical[:, 0]
        self.assertTrue((shift.norm(dim=-1) > 1.29).all())
        torch.testing.assert_close(shift, shift[:, :1].expand_as(shift))
        torch.testing.assert_close(self.exam["external_b"][:, 1] - shift[:, :1], self.visible["b"])
        torch.testing.assert_close(self.exam["external_mark"][:, 1] + shift[:, 0],
                                   self.exam["external_mark"][:, 0])
        torch.testing.assert_close(physical[:, 1] - physical[:, 1, :1],
                                   physical[:, 0] - physical[:, 0, :1])
        self.assertTrue((self.exam["hit"][:, 0] != self.exam["hit"][:, 1]).any())

    def test_same_predictions_precede_different_readings(self):
        v = self.visible
        a = lab.simulate_methods(self.net, v, self.exam["hit"], self.saved, 4)
        b = lab.simulate_methods(self.net, v, ~self.exam["hit"], self.saved, 4)
        for x, y in zip(a[:3], b[:3], strict=True):
            self.assertTrue(torch.equal(x, y))
        for (left, _), (right, _) in zip(a[3], b[3], strict=True):
            pick = left[0][0]
            self.assertTrue(torch.equal(pick[::2], pick[1::2]))
            self.assertTrue(torch.equal(pick, right[0][0]))
        self.assertFalse(torch.equal(a[3][-1][0][0][2], b[3][-1][0][0][2]))

    def test_no_spending_after_stop(self):
        p = torch.full((3, 2, len(DESIGNS)), .5)
        p[1, :, 0] = torch.tensor([.01, .99])
        p[2, :, 1] = torch.tensor([.46, .54])
        calls = []

        def read(rows, j):
            calls.extend(zip(rows.tolist(), j.tolist()))
            return torch.ones_like(rows, dtype=torch.bool)

        steps, out = lab.follow(p, len(lab.METHODS) - 1, self.saved, None, read)
        self.assertEqual(calls, [(1, 0)])
        self.assertEqual(out.tolist(), [-1, 1, -1])
        self.assertEqual(steps[0][1][0], 0.)
        # 差距太小被门槛过滤，信息增益仍大于零。
        self.assertGreater(lab.gain(p, torch.full((3,), .5))[2, 1], 0.)

    def test_design_split_locks_and_cost(self):
        self.assertEqual(len(DESIGNS.unique(dim=0)), 360)
        self.assertEqual(int(NOVEL.sum()), 180)
        for k in range(3):
            for mask in (NOVEL, ~NOVEL):
                self.assertTrue(torch.equal(DESIGNS[mask, k].unique(), DESIGNS[:, k].unique()))
        allowed = lab.restrictions("cpu", self.saved["locks"])
        self.assertTrue(torch.equal(allowed[5], ~NOVEL))
        self.assertTrue(torch.equal(allowed[6], NOVEL))
        for i, lock in enumerate(self.saved["locks"]):
            self.assertTrue((DESIGNS[allowed[i + 2], i] == lock).all())
        demo = lab.replay(7, self.report, self.saved)
        self.assertEqual(demo["examples"], self.report["examples"])
        for ex in demo["examples"]:
            for i, run in enumerate(ex["runs"]):
                self.assertEqual(run["cost"], len(run["steps"]) * lab.PRICE)
                self.assertLessEqual(run["cost"], 9)
                seen = set()
                for s in run["steps"]:
                    j = (s["dir"] * 5 + demo["frames"].index(s["frame"])) * 9 + s["site"]
                    self.assertNotIn(j, seen)
                    self.assertTrue(allowed[i, j])
                    self.assertEqual(s["novel"], bool(NOVEL[j]))
                    seen.add(j)

    def test_report_denominators(self):
        d = self.report
        self.assertEqual(d["vote"]["shared"], .5)
        self.assertEqual(d["n"], train.TEST * len(train.SEEDS))
        self.assertEqual([sum(row) for row in d["hidden"]], [d["n"]] * 3)
        for row in d["scores"]:
            self.assertEqual(sum(row["counts"]), 2 * d["n"])
            self.assertAlmostEqual(row["correct"] + row["wrong"] + row["abstain"], 1., places=5)
        self.assertEqual(sum(d["noiseCheck"][:3]), d["scores"][-1]["counts"][1])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        seed = train.SEEDS[0] * 100 + 2
        net = lab.Gate().cuda().eval()
        net.load_state_dict(self.saved["gate"])
        with train.precise_gpu():
            batch = scenes(lab.instruments("cuda"), train.TEST, seed, "cuda")
            result, _ = train.evaluate(net, self.saved, batch, seed)
        ref = self.report["runs"][0]
        for actual, expected in zip(result["scores"], ref["scores"], strict=True):
            for key in ("correct", "wrong", "abstain", "cost"):
                self.assertAlmostEqual(actual[key], expected[key], delta=.002)
        self.assertEqual(result["hidden"], ref["hidden"])


if __name__ == "__main__":
    unittest.main()
