"""第三十五课。验证时序、试用计分、拆分代价、实录与 CUDA 复现。"""
import json
import os
import unittest

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson34_memory import forecasts
from lesson34_world import prepare
import lesson35 as lab
import lesson35_eval as job
from lesson35_memory import parameters, predict, records, run_methods


class ReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.report["cal"]
        cls.data, cls.tape = prepare(instruments("cpu"), 2, 7, "cpu", cls.cal)
        cls.log = run_methods(cls.data, cls.cal, lambda t: cls.tape["truth"][t], trace=True)
        cls.stats, cls.masks = lab.audit(cls.tape["env"], cls.log, trace=True)

    def test_feedback_after_prediction(self):
        y = self.tape["truth"].clone()
        t = int((self.log["trialAge"][:, 0, 7] == 4).nonzero()[0, 0])
        y[t:] = 1-y[t:]
        order = []

        def result(i):
            order.append(i)
            return y[i]

        alt = run_methods(self.data, self.cal, result)
        self.assertEqual(order, list(range(len(y))))
        for k in ("post", "loss", "answer", "used"):
            self.assertTrue(torch.equal(alt[k][:t+1], self.log[k][:t+1]))
        for k in ("post", "action", "margin"):
            self.assertTrue(torch.equal(alt[k][:, :, :6], self.log[k][:, :, :6]))
            self.assertFalse(torch.equal(alt[k][:, :, 6:], self.log[k][:, :, 6:]))

    def test_future_observations(self):
        t = 183
        data = {k: v[:t+3].clone() for k, v in self.data.items()}
        data["hit"][t, :, 2] = ~data["hit"][t, :, 2]
        for k in ("bits", "hit"):
            data[k][t+1:] = ~data[k][t+1:]
        alt = run_methods(data, self.cal, lambda i: self.tape["truth"][i])
        for k in ("used", "post", "action", "margin"):
            torch.testing.assert_close(alt[k][:t], self.log[k][:t])
        torch.testing.assert_close(alt["used"][t], self.log["used"][t])
        torch.testing.assert_close(alt["post"][t, ..., :2], self.log["post"][t, ..., :2])

    def test_trial_on_four_fresh_rounds(self):
        log = self.log
        _, f = forecasts(self.data, self.cal)
        saved = records(f)
        self.assertTrue((log["used"][..., 2:] <= 7).all())
        for start, rig in (log["action"][..., 7] == 4).nonzero().tolist():
            frozen = parameters(saved[start])
            gain = torch.zeros(5)
            for t in range(start+1, min(start+5, len(saved))):
                prob, p = predict(*frozen, f["code"][t], f["evidence"][t], t)
                y = self.tape["truth"][t, rig]
                gain[:3] += log["loss"][t, rig, 3:6] + prob[rig].log()
                gain[3:] += (log["post"][t, rig, 6:, -1]-y)**2 - (p[rig, -1]-y)**2
                torch.testing.assert_close(log["margin"][t, rig, 3:], gain)
                self.assertTrue((log["trialAge"][t, rig, 3:] == t-start).all())
                if t == start+4:
                    action = log["action"][t, rig]
                    self.assertNotEqual(action[3], 5)
                    self.assertTrue(torch.equal(action[4:] == 5, gain[1:] <= 0))

    def test_split_cost_and_sources(self):
        log = self.log
        self.assertGreater(self.stats[7]["splits"], 0)
        for t, i, g in (log["action"] == 6).nonzero().tolist():
            self.assertIn(g, (5, 7))
            src, dst = (int(log[k][t, i, g])-1 for k in ("source", "slot"))
            self.assertEqual(src+1, log["used"][t, i, g])
            pre = log["cards"][t-1, i, g-2]
            self.assertGreaterEqual(pre[src, 2], 1)
            if g == 7:
                y = self.tape["truth"][t, i]
                gain = (log["fallback"][t, i]-y)**2-(log["post"][t, i, g, -1]-y)**2
            else:
                gain = log["fallbackLoss"][t, i]-log["loss"][t, i, g]
            self.assertLess(gain, 0)
            self.assertLess(.995*pre[src, 1]+gain, 0)
            if pre[dst, 0]:
                self.assertTrue((pre[:7, 0] > 0).all())
                scores = pre[:7, 1].clone()
                scores[src] = torch.inf
                self.assertEqual(scores.min(), scores[dst])
            after = self.masks[t, i, g]
            self.assertEqual(after[src] | after[dst], self.masks[t-1, i, g, src])
            self.assertTrue((log["cards"][t, i, g-2, [src, dst], 1:] == 0).all())

    def test_replay_and_budget(self):
        r = self.report
        self.assertEqual(r["history"], {"merges": 1166, "mixed": 929})
        for i, ex in enumerate(r["examples"]):
            actual = lab.example(i, self.data, self.tape, self.log, self.masks)
            self.assertEqual(json.loads(json.dumps(actual)), ex)
        for score in r["scores"]:
            self.assertEqual(score["total"], 18*r["n"]*r["rounds"])
            self.assertEqual(sum(score["answers"]), r["n"]*r["rounds"])
            self.assertLessEqual(score["stats"]["peak"], 8)
        for key, c in r["comparison"].items():
            a, b = (r["scores"][int(j)]["hits"] for j in key.split("-"))
            self.assertEqual(a-b, c["helped"]-c["hurt"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            base = instruments("cuda")
            parts = []
            for row in self.report["runs"]:
                d = job.batch(base, row["cal"], row["seed"])
                parts.append(d)
                for key, result in job.report(d).items():
                    self.assertEqual(result, row[key])
            pooled = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
            for key, result in job.report(pooled).items():
                self.assertEqual(result, self.report[key])


if __name__ == "__main__":
    unittest.main()
