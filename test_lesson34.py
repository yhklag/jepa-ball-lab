"""第三十四课。验证因果顺序、分段、八卡上限、选择规则和整批 GPU 复现。"""
import json
import os
import unittest

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson33_memory import fit
import lesson34 as lab
import lesson34_eval as job
from lesson34_memory import run_methods, segment
from lesson34_track import likelihoods
from lesson34_world import prepare


class CardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.report["cal"]
        cls.data, cls.tape = prepare(instruments("cpu"), 2, 7, "cpu", cls.cal)
        cls.log = run_methods(cls.data, cls.cal)

    def test_forecast_before_observation(self):
        # 把第 117 轮及以后全部翻转。读前速度、位置、选卡必须仍相同。
        t = 116
        changed = {k: v[:t+3].clone() for k, v in self.data.items()}
        for key in ("bits", "hit"):
            changed[key][t:] = ~changed[key][t:]
        alt = run_methods(changed, self.cal)
        for k, v in alt.items():
            end = t+int(k in ("used", "estimate", "velocity", "stationary"))
            torch.testing.assert_close(v[:end], self.log[k][:end])
        changed["bits"][t:] = self.data["bits"][t:t+3]
        changed["hit"][t, :, :2] = self.data["hit"][t, :, :2]
        alt = run_methods(changed, self.cal)
        torch.testing.assert_close(alt["post"][t, ..., :2], self.log["post"][t, ..., :2])

    def test_position_and_cut(self):
        # 21 格的两端与中点应分别重现旧表右、左、中心的测量似然。
        _, probes = likelihoods(self.data, self.cal, torch.linspace(-2.25, 2.25, 21))
        table = self.data["table"][..., [1, 6, 0], :]
        bits = self.data["hit"][..., None, None, :]
        truth = torch.where(bits, table, 1-table).cumprod(-1).permute(0, 1, 4, 2, 3)
        torch.testing.assert_close(probes[..., [0, 10, 20]], truth)
        bits = torch.zeros(9, 2, 3, dtype=torch.bool)
        bits[5:, 0] = True
        response = torch.ones(9, 2, 10)
        cut, lamps, sensors = segment(bits, response)
        self.assertEqual(cut[-1].tolist(), [4, 9])
        original = fit(bits, response)
        for a, b in zip((lamps, sensors), original):
            torch.testing.assert_close(a[:, 1], b[:, 1])
            torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
        # 新旧场景完全相反时，末段拟合中不应有被截掉的暗灯样本。
        self.assertTrue((lamps[-1, 0, :, 7] > lamps[-1, 0, :, 0]).all())

    def test_actions_and_contribution(self):
        log = self.log
        self.assertTrue(torch.equal(log["action"][..., 0] > 0, log["oldOffer"]))
        self.assertTrue(torch.equal(log["action"][..., 1:] > 0,
                                    log["offer"][..., None].expand_as(log["action"][..., 1:])))
        # 从可见账单独立重建每个策略的卡位、调用、衰减、重置和每次淘汰。
        for rig in range(2):
            for g in range(8):
                cards = {}
                for t in range(len(log["action"])):
                    action, slot, used, span = (int(log[k][t, rig, g]) for k in
                                                ("action", "slot", "used", "span"))
                    for record in cards.values():
                        record[2] *= .995
                    benefit = float(log["fallbackLoss"][t, rig, int(g > 0)]-log["loss"][t, rig, g])
                    if used:
                        self.assertGreaterEqual(t-cards[used][0], 4)
                        cards[used][1] += 1
                        cards[used][2] += benefit
                    else:
                        self.assertAlmostEqual(benefit, 0.)
                    if action in (0, 4):
                        self.assertEqual((slot, span), (0, 0))
                        continue
                    self.assertTrue(4 <= span <= 9)
                    if action == 1:
                        self.assertNotIn(slot, cards)
                    elif action == 2:
                        self.assertEqual(len(cards), 8)
                        if g >= 6:
                            self.assertAlmostEqual(cards[slot][2], min(x[2] for x in cards.values()), places=4)
                            self.assertLessEqual(cards[slot][2], 1e-5)
                        elif g == 4:
                            self.assertEqual(slot, min(cards, key=lambda k: (cards[k][1], cards[k][0])))
                        else:
                            self.assertEqual(slot, min(cards, key=lambda k: cards[k][0]))
                    else:
                        self.assertIn(g, (5, 7))
                    cards[slot] = [t, cards[slot][1], cards[slot][2]*.5] if action == 3 else [t, 0, 0.]
                self.assertEqual(len(cards), 8)

    def test_records(self):
        r = self.report
        self.assertEqual(r["history"]["split"]["rawMixed"], 505)
        self.assertEqual(r["history"]["full"], 187)
        self.assertEqual(r["history"]["detection"]["old"]["drift"], .2763674)
        for i, ex in enumerate(r["examples"]):
            actual = lab.example(i, self.data, self.tape, self.log)
            self.assertEqual(json.loads(json.dumps(actual)), ex)
        for group, score in enumerate(r["scores"]):
            self.assertEqual(score["total"], 18*r["n"]*r["rounds"])
            self.assertEqual(sum(score["answers"]), r["n"]*r["rounds"])
            a = score["audit"]
            self.assertLessEqual(a["peak"], 8)
            if group:
                self.assertEqual(a["writes"]+a["rejected"], r["split"]["n"])
            self.assertEqual(a["calls"], a["mixedCalls"]+a["wrongCalls"]+a["cleanHits"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            base = instruments("cuda")
            previous = json.loads(job.last.REPORT.read_text("utf8"))
            self.assertEqual(job.history(base, previous), self.report["history"])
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
