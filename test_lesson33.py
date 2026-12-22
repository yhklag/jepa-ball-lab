"""第三十三课。独立核验读前决策、建卡时间、追球证据与整批 GPU 结果。"""
import json
import math
import os
import unittest

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
import lesson33 as lab
import lesson33_eval as job
from lesson33_memory import CAPACITY, WINDOW, fit, trust
from lesson33_world import ROUNDS, SHIFT, prepare, schedule


class OpenWorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.report["cal"]
        cls.data, cls.tape = prepare(instruments("cpu"), 4, 7, "cpu", cls.cal)
        cls.log = lab.run_methods(cls.data, cls.cal)

    def test_hidden_environments(self):
        s = schedule(64, job.SEEDS[0])
        for i in range(64):
            starts = s["age"][:, i] == 0
            order = s["env"][starts, i]
            self.assertEqual(order[:5].sort().values.tolist(), list(range(5)))
            self.assertEqual(order[5:].sort().values.tolist(), list(range(5)))
            self.assertTrue((order.diff() != 0).all())
            self.assertEqual(int(s["returning"][starts, i].sum()), 5)
            for back in (True, False):
                drifting = (s["kind"][:, i] == 2) & (s["returning"][:, i] == back)
                x = s["dx"][drifting, i]
                self.assertAlmostEqual(float(x.min()), -SHIFT)
                self.assertAlmostEqual(float(x.max()), SHIFT)
                self.assertTrue((x.diff().abs() > 0).all())
        both = (s["fp"] > 0) & (s["fn"] > 0)
        self.assertTrue(torch.equal(both, s["kind"] == 3))

    def test_prefix_and_read_before_write(self):
        t = 95
        amended = {k: v.clone() for k, v in self.data.items() if k in ("table", "hit", "bits")}
        amended["bits"][t:] = ~amended["bits"][t:]
        amended["hit"][t:] = ~amended["hit"][t:]
        alt = lab.run_methods(amended, self.cal)
        for k, v in self.log.items():
            end = t + int(k in ("used", "weight"))
            torch.testing.assert_close(v[:end], alt[k][:end])
        # 只改本轮追球不应改变校准预测，改第三读不应改变前两读。
        amended["bits"] = self.data["bits"]
        amended["hit"][t:, :, :2] = self.data["hit"][t:, :, :2]
        alt = lab.run_methods(amended, self.cal)
        torch.testing.assert_close(alt["prob"][t], self.log["prob"][t])
        torch.testing.assert_close(alt["post"][t, ..., :2], self.log["post"][t, ..., :2])

    def test_weights_joint_and_frozen_cards(self):
        bits, hit, table = (self.data[k] for k in ("bits", "hit", "table"))
        g = trust(bits, self.cal)
        torch.testing.assert_close(g["post"].sum(-1), torch.ones_like(g["weight"]))
        torch.testing.assert_close(g["weight"][1:], torch.sigmoid(
            .9*g["weight"][:-1].logit() + (g["b"][:-1]/g["a"][:-1]).log()))
        q = torch.where(hit[..., None, None, :], table, 1-table).prod(-1)
        response = q.mean(2)
        lamps, models = fit(bits, response)
        for matrix in (models, lamps):
            torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix[..., 0]))
        log = self.log
        for i in range(bits.size(1)):
            cards = {}
            for t in range(ROUNDS):
                new, used = (int(log[k][t, i]) for k in ("created", "used"))
                if new:
                    self.assertTrue(log["alarm"][t, i])
                    self.assertTrue(len(cards) < CAPACITY and new == 1+len(cards))
                    self.assertGreaterEqual(t-max(cards.values(), default=-1), WINDOW)
                    cards[new] = t
                if not used:
                    torch.testing.assert_close(log["prob"][t, i, 3], log["prob"][t, i, 4])
                    torch.testing.assert_close(log["post"][t, i, 3], log["post"][t, i, 4])
                    continue
                birth = cards[used]
                self.assertGreaterEqual(t-birth, 4)
                a, b, c = bits[t, i].long()
                torch.testing.assert_close(lamps[birth, i, t%3, 4*a+2*b+c], log["prob"][t, i, 4])
                weights = models[birth, i, a]
                joint = (weights*q[t, i]).sum(1)
                torch.testing.assert_close(joint[1]/joint.sum(), log["post"][t, i, 4, -1])
                torch.testing.assert_close(joint.mean(), log["chase"][t, i, 4])
        self.assertTrue((log["used"] > 0).any())
        self.assertTrue(torch.equal(log["alarm"][5:], log["score"][5:] >= math.log(4)))
        self.assertFalse(log["alarm"][:5].any())

    def test_replay_and_budget(self):
        r = self.report
        for i, ex in enumerate(r["examples"]):
            actual = lab.example(i, self.data, self.tape, self.log)
            self.assertEqual(json.loads(json.dumps(actual)), ex)
        self.assertEqual(self.data["bits"].numel(), self.data["hit"].numel())
        self.assertTrue((self.data["design"].sort(-1).values.diff(dim=-1) > 0).all())
        for s in r["scores"]:
            self.assertEqual(sum(s["answers"]), r["rounds"]*r["n"])
            self.assertEqual(s["total"], 18*sum(s["answers"]))
        self.assertEqual(r["reuse"]["n"], 3*r["n"])
        self.assertLessEqual(r["reuse"]["reactive"], r["reuse"]["hit"])
        self.assertLessEqual(r["reuse"]["hit"], r["reuse"]["eligible"])
        self.assertEqual(r["reuse"]["hitSteps"], sum(r["reuse"]["byAge"]))

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            base = instruments("cuda")
            self.assertEqual(job.summarize("cuda"), self.report["history"] |
                             {"methods": tuple(self.report["history"]["methods"])})
            parts = []
            for row in self.report["runs"]:
                data = job.batch(base, row["cal"], row["seed"])
                parts.append(data)
                for k, v in job.report(data).items():
                    self.assertEqual(v, row[k])
            for k, v in job.report({k: torch.cat([p[k] for p in parts]) for k in parts[0]}).items():
                self.assertEqual(v, self.report[k])


if __name__ == "__main__":
    unittest.main()
