"""第二十九课。验证故障、实验隔离、逐步后验、历史归因与同成本比较。"""
import csv
import json
import os
import unittest

import torch

import lesson29 as lab
import lesson29_eval as evaluate
import lesson29_world as world
from lesson28_world import DESIGNS, SITES, RADIUS, scenes


class Lesson29Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.demo = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.demo["runs"][0]["cal"]
        cls.visible, cls.exam = scenes(lab.instruments("cpu"), 24, 319, "cpu")
        cls.paths, cls.rates = lab.predictions(cls.visible, cls.cal)
        cls.tape = world.readings(cls.exam, 319, showcase=True)

    def test_five_failures_and_control(self):
        normal = world.readings(self.exam, 319, clean=True)
        self.assertTrue(torch.equal(normal["hit"][:, :, 0], self.exam["hit"]))
        state = self.tape["state"]
        self.assertEqual(len(state[:, 0].unique()), 6)
        affected = self.tape["hit"][:, :, 0]
        original = self.exam["hit"]
        for fault in range(1, 6):
            mask = state[:, 0] == fault
            self.assertTrue((affected[mask] != original[mask]).any())
            if fault == 1:
                self.assertTrue((affected[mask] >= original[mask]).all())
            if fault == 2:
                self.assertTrue((affected[mask] <= original[mask]).all())
        shared = state[:, 0] == 5
        shift = self.tape["shift"]
        self.assertTrue((state[shared, 1] == 5).all())
        self.assertTrue(torch.equal(shift[shared, 1], shift[shared, 0]))
        self.assertFalse((state[:, 2:] == 5).any())
        site = shift.new_tensor(SITES)[DESIGNS[:, 2]]
        d = (self.exam["earlier"] - site).norm(dim=-1)
        late = state[:, 0] == 4
        self.assertTrue(torch.equal(affected[late], (d + self.exam["jitter"] <= RADIUS)[late]))

    def test_falsification_uses_alternative_as_reference(self):
        p = torch.tensor([[[.01, .5], [.5, .99]]])
        self.assertEqual(int(lab.falsify(p, torch.tensor([.1])).argmax()), 0)
        self.assertEqual(int(lab.falsify(p, torch.tensor([.9])).argmax()), 1)
        same = p[:, :1].expand_as(p)
        self.assertTrue((lab.falsify(same, torch.tensor([.2])) == 0).all())

    def test_only_paid_bits_change_decisions(self):
        tape = self.tape["hit"].flatten(0, 1)
        priors = self.rates.new_tensor(self.cal["priors"])
        for method in range(len(lab.METHODS)):
            paid = torch.zeros_like(tape)

            def read(rows, gate, pick):
                self.assertFalse(paid[rows, gate, pick].any())
                paid[rows, gate, pick] = True
                return tape[rows, gate, pick]

            steps, result = lab.follow(self.rates, priors, method, read)
            expected = torch.stack([s["pick"] >= 0 for s in steps]).sum(0)
            self.assertTrue(torch.equal(paid.sum((1, 2)), expected))
            self.assertLessEqual(int(expected.max()), 3)
            altered = torch.where(paid, tape, ~tape)
            other, answers = lab.follow(self.rates, priors, method, lambda r, g, j: altered[r, g, j])
            self.assertTrue(torch.equal(result, answers))
            for a, b in zip(steps, other, strict=True):
                for k in ("pick", "gate", "prior", "on", "off", "post"):
                    self.assertTrue(torch.equal(a[k], b[k]))
            self.assertTrue(torch.equal(steps[0]["pick"][::2], steps[0]["pick"][1::2]))

    def test_joint_fault_posterior(self):
        logs = lab.run_methods(self.rates, self.cal, self.tape["hit"])
        prior = self.rates.new_tensor(self.cal["priors"])
        # 单独用双精度枚举主门的 8 个隐状态，核对独立门更新的联合后验。
        for i in range(12):
            weight = prior.double().repeat(2, 1) * .5
            for step in logs[-1][0]:
                j = step["pick"][i]
                if j < 0:
                    break
                term = self.rates[i // 2, :, :, j].double()
                if step["review"][i]:
                    self.assertAlmostEqual(float(weight[1].sum()), float(step["prior"][i]), places=5)
                    term = (term * prior).sum(1, keepdim=True)
                weight *= term if step["hit"][i] else 1 - term
                weight /= weight.sum()
                if step["review"][i]:
                    self.assertAlmostEqual(float(weight[1].sum()), float(step["post"][i]), places=5)
                    self.assertAlmostEqual(float(1 - weight[:, 0].sum()), float(step["alarm"][i]), places=5)

    def test_demo_and_stopping(self):
        replay = lab.run_experiment(7)
        for ex, ref in zip(replay["examples"], self.demo["examples"], strict=True):
            for i, run in enumerate(ex["runs"]):
                self.assertEqual(run["answer"], ref["runs"][i]["answer"])
                self.assertEqual(run["cost"], 3 * len(run["steps"]))
                seen, reviews = set(), 0
                for s in run["steps"]:
                    j = s["dir"], s["frame"], s["site"]
                    self.assertNotIn(j, seen)
                    seen.add(j)
                    if s["review"]:
                        self.assertGreaterEqual(i, 2)
                        self.assertEqual(s["gate"], 1 if i == 2 else 2 + reviews)
                        reviews += 1
                    else:
                        self.assertEqual(s["gate"], 0)
                        self.assertEqual(reviews, 0)
                    self.assertEqual(s["post"], s["on"] if s["hit"] else s["off"])
                self.assertEqual(run["answer"], int(lab.decide(torch.tensor(run["posterior"]),
                                                              .99 if i == 1 else .9)))
        self.assertEqual(self.demo["examples"][2]["runs"][-1]["answer"], 0)
        self.assertNotEqual(self.demo["examples"][7]["runs"][-1]["answer"], self.demo["examples"][7]["truth"])

    def test_matched_budget_and_error_accounting(self):
        for part in ("historical", "control", "fresh"):
            r = self.demo[part]
            self.assertEqual(len({(s["n"], s["cost"]) for s in r["matched"][2:]}), 1)
            self.assertEqual(sum(s["n"] for s in r["byFault"]), r["n"])
            self.assertEqual(sum(s["checked"] for s in r["byFault"]), r["matched"][2]["n"])
            for s in r["scores"]:
                self.assertEqual(sum(s["counts"]), r["n"])
                self.assertEqual(s["fix"] + s["withhold"] + s["still"], r["scores"][0]["counts"][1])
                self.assertEqual(s["still"] + s["breaks"], s["counts"][1])
                self.assertLessEqual(s["cost"], 9)
        with (lab.RUNS / "lesson29_errors.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 98)
        self.assertEqual(len({tuple(row[:3]) for row in rows}), len(rows))
        self.assertTrue(all(row[2] != row[5] and float(row[4]) >= .90 for row in rows))

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        run = self.demo["runs"][0]
        with evaluate.precise_gpu():
            base = lab.instruments("cuda")
            for name in ("historical", "fresh"):
                seed = run[name + "Seed"]
                batch = scenes(base, evaluate.N, seed, "cuda")
                data = evaluate.evaluate(self.cal, *batch, seed, name == "historical")
                result = evaluate.report(data)
                for s, ref in zip(result["scores"], run[name]["scores"], strict=True):
                    for k in ("wrong", "correct", "cost", "abstain"):
                        self.assertAlmostEqual(s[k], ref[k], delta=.002)


if __name__ == "__main__":
    unittest.main()
