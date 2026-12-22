"""第三十一课。按设备独立核对记忆、观测权限、结算以及 GPU 结果。"""
import json
import os
import unittest

import torch

import lesson31 as lab
import lesson31_eval as job
import lesson31_wiring as wire
from lesson31_world import DIRECTIONS, MAX_READS, PRIOR, ROUNDS, prepare


class ExperienceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.data, cls.tape = prepare(lab.instruments("cpu"), 16, 42, "cpu", cls.report["cal"])
        cls.logs = lab.run_methods(cls.data, cls.tape)

    def test_marginal_only_and_likelihood(self):
        for i, log in enumerate(self.logs):
            start = torch.tensor(PRIOR).expand(16, 3)
            for t, r in enumerate(log):
                mass = .5 * start.repeat(1, 2)
                for s in r["steps"]:
                    torch.testing.assert_close(s["pre"][:, 0], mass[:, 3:].sum(1))
                    torch.testing.assert_close(s["pre"][:, 1:], mass[:, :3]+mass[:, 3:])
                    rows = s["live"].nonzero().flatten()
                    p = self.data["table"][t, rows, :, s["pick"][rows]]
                    mass[rows] *= torch.where(s["hit"][rows, None], p, 1-p)
                    mass /= mass.sum(1, keepdim=True)
                    torch.testing.assert_close(s["post"][:, 1:], mass[:, :3]+mass[:, 3:])
                if i:
                    start = mass[:, :3]+mass[:, 3:]
        # 在第一局，没有任何设备历史。之后两个定额组才能出现差异。
        for a, b in zip(self.logs[0][0]["steps"], self.logs[1][0]["steps"]):
            self.assertTrue(torch.equal(a["pick"], b["pick"]))
            torch.testing.assert_close(a["post"], b["post"])

    def test_no_truth_or_unpaid_bits(self):
        observed = torch.zeros_like(self.tape["bits"])
        calls = 0

        def read(t, rows, action, repeat):
            nonlocal calls
            self.assertFalse(((action < DIRECTIONS) & (repeat != 0)).any())
            slot = torch.where(action < DIRECTIONS, action,
                               DIRECTIONS + (action-DIRECTIONS)*MAX_READS + repeat)
            self.assertFalse(observed[t, rows, slot].any())
            observed[t, rows, slot] = True
            calls += rows.numel()
            return self.tape["bits"][t, rows, slot]

        lab.follow(self.data["table"], self.data["first"], 3, read)
        self.assertEqual(calls, 16 * ROUNDS * 3)
        # 反转所有未购买的比特，移除真值，只留测量带。决策和记忆应当完全相同。
        changed = {"bits": self.tape["bits"] ^ ~observed}
        alt = lab.run_methods(self.data, changed)[3]
        for a, b in zip(self.logs[3], alt):
            self.assertTrue(torch.equal(a["answer"], b["answer"]))
            for p, q in zip(a["steps"], b["steps"]):
                for key in ("pick", "post", "hit", "live"):
                    self.assertTrue(torch.equal(p[key], q[key]))

    def test_budget_prefix_and_expiry(self):
        for m, log in enumerate(self.logs):
            bank = torch.zeros_like(log[0]["count"])
            for r in log:
                self.assertTrue(torch.equal(bank, r["bank"]))
                count = sum(s["live"].int() for s in r["steps"])
                self.assertTrue(torch.equal(count, r["count"]))
                self.assertTrue((count >= 2).all() and (count <= 5).all())
                self.assertTrue((r["forced"] <= (count-3).clamp_min(0)).all())
                if m == 3:
                    self.assertFalse(((count > 3) & ~r["hard"] & ~r["settling"]).any())
                if m < 2:
                    self.assertTrue((count == 3).all())
                if m != 2:
                    bank = bank + 3 - count
                self.assertTrue(torch.equal(bank, r["left"]))
                self.assertTrue((bank >= 0).all())
                if m == 3:
                    self.assertTrue((bank <= 2).all())
            self.assertFalse(bank.any())

    def test_forced_third_is_not_a_fourth(self):
        # 条件概率完全相同，不会主动加测。若倒数第二局有两次结余，只需读三次。
        table = torch.full((4, 1, 6, DIRECTIONS+2), .5)
        log = lab.follow(table, torch.zeros((4, 1), dtype=torch.long), 4,
                         lambda t, rows, a, r: torch.ones_like(a, dtype=torch.bool))
        self.assertEqual([int(r["count"]) for r in log], [2, 2, 3, 5])
        self.assertEqual([int(r["forced"]) for r in log], [0, 0, 0, 2])

    def test_report_and_demo(self):
        report = self.report
        self.assertEqual(json.loads(json.dumps(lab.replay(7, report))), report)
        n = report["n"] * ROUNDS
        for i, s in enumerate(report["scores"]):
            self.assertEqual(sum(s["answers"]), n)
            self.assertEqual(sum(s["histogram"]), n)
            self.assertEqual(sum((k+2)*v*3 for k, v in enumerate(s["histogram"])), s["total"])
            if i != 2:
                self.assertEqual(s["total"], n * 9)
                self.assertEqual(s["saved"], s["extra"])
        self.assertEqual(sum(map(sum, report["afterThree"]["all"])),
                         sum(report["scores"][3]["histogram"][2:]))

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with job.precise_gpu():
            base = lab.instruments("cuda")
            for record in self.report["runs"]:
                scored = job.report(job.batch(base, record["cal"], record["seed"]))
                for k, v in scored.items():
                    self.assertEqual(v, record[k])
            wiring = wire.summarize(self.report["wiring"]["seed"], "cuda")
            self.assertEqual(json.loads(json.dumps(wiring)), self.report["wiring"])


if __name__ == "__main__":
    unittest.main()
