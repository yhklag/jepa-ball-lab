"""第二十六课。诊断的观测边界、推力配对、反证与可撤回性。"""
import json
import os
import unittest

import torch

import lesson26 as lab
import lesson26_train as train


class Lesson26Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.demo = json.loads((lab.RUNS / "lesson26.json").read_text("utf8"))

    def test_frequency_must_recur_in_fresh_trials(self):
        ctrl = lab.Inspector(2, "cpu")
        paths = torch.zeros(2, 2, 12, 2)
        paths[:, 1, 3:] = 2
        for t in range(lab.WARMUP):
            ctrl.observe(paths, paths[:, t % 2])
        for _ in range(20):
            row = ctrl.observe(paths, paths[:, 0])
            self.assertFalse(row["alarm"].any())
            if row["pending"].all():
                break
        self.assertTrue(row["pending"].all())
        # 同样的怀疑。新样本只有第一局继续支持。
        for t in range(8):
            row = ctrl.observe(paths, paths[torch.arange(2), [0, t % 2]])
            if t < 7:
                self.assertFalse(row["alarm"].any())
        self.assertEqual(row["alarm"].tolist(), [True, False])
        self.assertEqual(row["post"][1].item(), .5)

    def test_shared_reference_cannot_resolve_all_bias(self):
        # 预测器向右偏和相机向左偏，残差完全相同。不要声称能从单个残差区分。
        ctrl = lab.Inspector(2, "cpu")
        path = torch.zeros(2, 2, 12, 2)
        path[:, 1, 3:, 1] = 2
        for t in range(lab.WARMUP):
            ctrl.observe(path, path[:, t % 2])
        biased = path.clone()
        biased[0, :, :, 0] += 1.4
        for t in range(8):
            seen = path[:, t % 2].clone()
            seen[1, :, 0] -= 1.4
            row = ctrl.observe(biased, seen)
        self.assertEqual(row["label"].tolist(), [2, 2])
        torch.testing.assert_close(row["drift"], torch.full((2,), 1.4))
        torch.testing.assert_close(ctrl.forecast(biased)[0], path[0].mean(0))

    def test_budget_and_pairs(self):
        trial = self.demo["challenge"]["example"]
        runs = trial["runs"]
        for run in runs:
            self.assertEqual(len(run), lab.TRIALS)
            spent = 0
            for i, row in enumerate(run):
                spent += row["action"][1]
                self.assertAlmostEqual(spent, row["spent"], places=5)
                self.assertEqual(row["lag"], runs[0][i]["lag"])
                if i:
                    self.assertEqual(row["prior"], run[i - 1]["post"])
                for d in row["removed"]:
                    self.assertGreater(row["prior"][lab.TIMES.index(d)], 0.)
                    self.assertEqual(row["post"][lab.TIMES.index(d)], 0.)
                self.assertAlmostEqual(sum(row["post"]), 1., delta=3e-6)
            self.assertAlmostEqual(spent, lab.BUDGET)
        for i, j in ((1, 2), (3, 4)):
            self.assertEqual([o["action"][1] for o in runs[i]], [o["action"][1] for o in runs[j]])
        for run in runs[3:]:
            self.assertEqual(sorted(o["action"][1] for o in run), [.675] * 16 + [2.025] * 16)
        self.assertTrue(all(x["post"] == [.3, .3, .2, .2] for x in runs[0]))

    def test_reinstate_seed_13(self):
        ex = lab.run_experiment(13)["challenge"]["example"]
        run = ex["runs"][2]
        self.assertEqual(ex["real"], 7)
        self.assertEqual(run[13]["removed"], [7, 9])
        self.assertEqual(run[18]["lag"], 7)
        self.assertEqual(run[20]["restored"], [7])
        self.assertEqual(run[20]["prior"][2], 0.)
        self.assertGreater(run[21]["prior"][2], 0.)
        self.assertEqual(run[-1]["post"][3], 0.)

    def test_reference_and_cpu_replay(self):
        base = self.demo["baseline"]
        self.assertEqual((base["total"], base["old"]), (768, 77))
        self.assertEqual(base["residual"] + base["frequency"], base["old"])
        self.assertLess(base["new"], base["old"])
        result = lab.run_experiment(self.demo["seed"])
        for fresh, saved in zip(result["diagnosis"]["examples"], self.demo["diagnosis"]["examples"], strict=True):
            for t, (x, y) in enumerate(zip(fresh["steps"], saved["steps"], strict=True)):
                for k in ("action", "lag", "old", "alarm", "label", "pending"):
                    self.assertEqual(x[k], y[k])
                if t:
                    self.assertAlmostEqual(x["prior"], fresh["steps"][t - 1]["post"])
            for k in ("seen", "fixed", "raw"):
                torch.testing.assert_close(torch.tensor([s[k] for s in fresh["steps"]]),
                                           torch.tensor([s[k] for s in saved["steps"]]), atol=3e-5, rtol=1e-5)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with train.training.precise_gpu():
            enc, net = lab.frozen_encoder()[0].cuda(), lab.frozen_gru().cuda()
            model = lab.predictor().cuda().eval()
            model.load_state_dict(torch.load(lab.WEIGHTS, map_location="cuda", weights_only=True))
            raw = train.assess(enc, net, model)
            row, _ = train.summarize(raw)
        ref = self.demo["runs"][0]
        self.assertEqual(row["baseline"], ref["baseline"])
        for key, fields in (("diagnosis", ("old", "new", "correct", "fixed")),
                            ("challenge", ("reject", "keep", "both", "tail", "shadow"))):
            for x, y in zip(row[key], ref[key], strict=True):
                for field in fields:
                    self.assertAlmostEqual(x[field], y[field], delta=.002)
        actions = raw[3]["action"]
        torch.testing.assert_close(actions[1] % 3, actions[2] % 3)
        torch.testing.assert_close(actions[3] % 3, actions[4] % 3)
        self.assertTrue(((actions[3:] % 3 == 2).sum(-1) == 16).all())
        self.assertTrue(torch.equal(raw[3]["prior"][:, :, 1:], raw[3]["post"][:, :, :-1]))


if __name__ == "__main__":
    unittest.main()
