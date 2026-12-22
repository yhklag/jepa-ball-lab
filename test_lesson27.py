"""第二十七课。可辨识性、不可见数据隔离、补测计费及 CUDA 复算。"""
import json
import os
import unittest

import torch

import lesson27 as lab
import lesson27_train as train
from lesson27_world import scenes


class Lesson27Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads((lab.RUNS / "lesson27.json").read_text("utf8"))
        cls.saved = torch.load(lab.WEIGHTS, weights_only=True, map_location="cpu")
        cls.batch = scenes(*lab.instruments("cpu"), 32, 217, "cpu", twins=True)

    def test_identical_evidence_opposite_truths(self):
        batch = self.batch
        paired = lab.observations(batch)
        self.assertTrue((batch["truth"][::2, 0] != batch["truth"][1::2, 0]).all())
        for mask in (0, 2, 8, 10):
            self.assertTrue(torch.equal(paired[::2, mask], paired[1::2, mask]))
        for mask in (1, 4):
            self.assertTrue((paired[::2, mask] != paired[1::2, mask]).any(1).all())
        blind = lab.observations(train.blind_copy(batch))
        self.assertTrue(torch.equal(blind[::2], blind[1::2]))

    def test_unpaid_readings_are_hidden(self):
        x = self.batch
        ref = lab.observations(x)
        for bit, key, col in ((1, "marker", None), (2, "paths", 3), (4, "paths", 2), (8, "reverse", None)):
            altered = {k: v.clone() for k, v in x.items()}
            target = altered[key] if col is None else altered[key][:, col]
            target.zero_()
            altered["truth"].zero_()
            altered["actual"].zero_()
            z = lab.observations(altered)
            unpaid = torch.arange(16) & bit == 0
            self.assertTrue(torch.equal(z[:, unpaid], ref[:, unpaid]))
            self.assertFalse(torch.equal(z[:, ~unpaid], ref[:, ~unpaid]))

    def test_policy_reads_only_purchased_evidence(self):
        p = torch.full((2, 16, 4, 5), .2)
        order = torch.arange(4).expand(2, -1)
        rule = self.saved["rule"]
        paths, answer = lab.follow(p, 4, rule, order)
        self.assertEqual(answer.tolist(), [-1, -1])
        self.assertEqual(paths[:, -1].tolist(), [15, 15])
        # 首个实验结果足够时不应再读其余三个实验。
        p[0, paths[0, 1], 0] = torch.tensor([.90, .1, 0., 0., 0.])
        changed, answer = lab.follow(p, 4, rule, order)
        self.assertTrue(torch.equal(changed[:, :2], paths[:, :2]))
        self.assertTrue((changed[0, 1:] == paths[0, 1]).all())
        self.assertEqual(answer.tolist(), [0, -1])
        self.assertEqual(train.best_fixed(p[:, :, 0])[0], int(paths[0, 1]).bit_length() - 1)

    def test_demo_and_cost(self):
        demo = lab.replay(self.report["seed"], self.report, self.saved)
        for actual, ref in zip(demo["examples"], self.report["examples"], strict=True):
            for m, (run, expected) in enumerate(zip(actual["runs"], ref["runs"], strict=True)):
                last, paid = 0, 0
                for step, want in zip(run, expected, strict=True):
                    if step["probe"] >= 0:
                        bit = 1 << step["probe"]
                        self.assertFalse(last & bit)
                        last |= bit
                        paid += lab.COSTS[step["probe"]]
                    self.assertEqual((step["mask"], step["cost"]), (last, paid))
                    self.assertEqual((step["mask"], step["answer"]), (want["mask"], want["answer"]))
                    for prob in step["probs"]:
                        self.assertAlmostEqual(sum(prob), 1., delta=.00004)
                if m == 5:
                    self.assertEqual(paid, sum(lab.COSTS))
                if m and run[-1]["answer"] != -1:
                    self.assertGreaterEqual(max(run[-1]["probs"][0]), lab.THRESHOLD)
        for ex in demo["examples"][1:3]:
            self.assertIsNone(ex["paths"][2])
            self.assertIsNone(ex["marker"])
            self.assertEqual(ex["runs"][4][-1]["answer"], -1)
            self.assertEqual(ex["runs"][4][-1]["cost"], 9)

    def test_coverage_and_reliability(self):
        p = self.report["policy"]
        for row in p["scores"] + p["jointScores"] + [p["bestFixed"]]:
            self.assertAlmostEqual(row["correct"] + row["wrong"] + row["abstain"], 1., places=5)
        self.assertLessEqual(p["floor"], p["scores"][4]["cost"])
        self.assertEqual(self.report["twins"]["single"], .5)
        self.assertEqual(self.report["twins"]["motion"], .5)
        self.assertGreater(self.report["reliability"]["joint"], 0)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with train.precise_gpu():
            x = train.exams(lab.instruments("cuda"))
            net = lab.reader(self.saved["width"]).cuda().eval()
            net.load_state_dict(self.saved["net"])
            row, _, _ = train.evaluate(net, self.saved["temp"], self.saved["rule"].cuda(), x)
        expected = self.report["runs"][0]
        for key in ("single", "motion", "camera", "marker", "abstain"):
            self.assertAlmostEqual(row["twins"][key], expected["twins"][key], delta=.002)
        for key in ("jointAccuracy", "accuracy", "weighted", "uniform"):
            self.assertAlmostEqual(row["reliability"][key], expected["reliability"][key], delta=.002)
        for a, b in zip(row["policy"]["scores"], expected["policy"]["scores"], strict=True):
            for k in ("cost", "correct", "wrong", "abstain"):
                self.assertAlmostEqual(a[k], b[k], delta=.002)


if __name__ == "__main__":
    unittest.main()
