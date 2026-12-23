"""第三十九课。信息价值、因果约束、预算、记录一致性与 GPU 推演。"""
from contextlib import closing
import json
import math
import os
import unittest

import torch

from lesson36_world import LIMIT
from lesson37 import interactive
from lesson39 import REPORT, play, run_experiment
from lesson39_eval import contrast, evaluate
from lesson39_plan import GPU, information, scores, select
from lesson39_sense import exam, library
from lesson39_world import move


class Lesson39(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = interactive()
        cls.data = json.loads(REPORT.read_text("utf8"))

    def test_information_requires_a_different_optimum(self):
        # 同样一比特，若两条分支都该选择同一动作，信息价值应为零。
        event = torch.tensor([[0., 1.], [0., 1.], [1., 1.]])
        losses = torch.tensor([[[0., 1.], [.2, .8]], [[0., 1.], [1., 0.]], [[0., 1.], [1., 0.]]])
        entropy, value = information(losses, event)
        torch.testing.assert_close(entropy, torch.tensor([1., 1., 0.]))
        torch.testing.assert_close(value, torch.tensor([0., .5, 0.]))

    def test_push_budget_and_terminal(self):
        a = torch.tensor([[[1., 0.], [0., 0.]]]).expand(3, -1, -1)
        estimates = torch.ones(3, 2, 2, 8)
        estimates[:, 0, :, 0] = .1
        estimates[:, 0, 0, 1] = 0
        left = torch.tensor([0, 1, 2])
        for group in range(5):
            r = select(estimates, a, left, 2, group)
            self.assertEqual(r["action"][0].tolist(), [0., 0.])
            self.assertFalse(r["value"][:2].any())
            r = select(estimates[..., :2], a, left, 1, group)
            self.assertFalse(r["probe"].any())
            self.assertFalse(r["value"].any())

    def test_same_observations_same_decision(self):
        p = torch.tensor([[6., 16.], [6., 16.]])
        opening = p, torch.zeros_like(p), torch.tensor([[23., 16.], [23., 16.]])
        wall = library()[0, [0, 1]].clone()
        wall[1, 0, 1:3] = torch.tensor([3., 28.])
        r = play(self.models, opening, wall, 3, 4)
        torch.testing.assert_close(r["path"][0, :16], r["path"][1, :16])
        s = r["steps"][1]
        torch.testing.assert_close(s["action"][0], s["action"][1])
        torch.testing.assert_close(s["belief"]["prob"][0], s["belief"]["prob"][1])

    def test_replays(self):
        for example in [self.data, *self.data["cases"]]:
            case = {k: example[k] for k in ("seed", "world", "goal", "budget")}
            demo = run_experiment(**case)
            if example is self.data:
                for key in demo:
                    self.assertEqual(demo[key], self.data[key])
            for r in demo["plays"]:
                self.assertEqual(r["frames"], len(r["path"]))
                self.assertLessEqual(r["frames"], 80)
                left = case["budget"]
                self.assertEqual(len(r["steps"]), (r["frames"]-1)//16+1)
                for s in r["steps"]:
                    self.assertEqual(s["left"], left)
                    power = math.hypot(*s["action"])
                    self.assertLessEqual(power, LIMIT+1e-5)
                    left -= int(power > 1e-6)
                    self.assertGreaterEqual(left, 0)
                    if not left or s["at"] == 64:
                        self.assertFalse(s["probe"])
                    if s["prob"]:
                        self.assertAlmostEqual(sum(s["prob"]), 1, places=5)
                self.assertEqual(r["hit"], all(math.dist(p, case["goal"]) <= 3 for p in r["path"][-3:]))

    def test_structure_revision(self):
        r = run_experiment(116, 2, [24, 18], 3)["plays"][4]
        self.assertEqual([s["kind"] for s in r["steps"]], [-1, 4, 2])
        self.assertTrue(r["steps"][2]["alert"] and r["hit"])

    def test_contrast_uses_only_past_motion(self):
        # 第一个球穿缺口，第二个球碰实心段。第三个球虽穿缺口，但首段已经结算。
        p = torch.tensor([[8., 16.], [8., 9.], [8., 16.]])
        v = torch.tensor([[1., 0.]]).expand_as(p)
        w = torch.tensor([[[16., 4., 13., 0., 0.], [16., 19., 28., 0., 0.]]]).expand(3, -1, -1)
        r = dict(path=move(p, v, w, 0)[0], frames=torch.tensor([19, 19, 12]),
                 steps=[dict(action=torch.zeros_like(p)), {}])
        self.assertEqual(contrast((p, v, None), w, r).tolist(), [False, True, True])

    def test_paired_accounting(self):
        old = self.data["legacy"]
        base, fixed, value = old["hits"]
        self.assertEqual((old["lost"], old["saved"]), (19, 13))
        self.assertEqual(fixed-base, old["saved"]-old["lost"])
        self.assertEqual(value-fixed, old["recovered"]+old["kept"]-old["saved"]+old["newWins"]-old["newLosses"])
        self.assertEqual(len(self.data["stats"]), 20)
        for g in self.data["stats"]:
            for p in g["pairs"]:
                self.assertEqual(g["rows"][p["new"]]["hits"]-g["rows"][p["base"]]["hits"], p["saved"]-p["lost"])
            for row, counts in zip(g["rows"], g["hitsBySeed"], strict=True):
                self.assertEqual(row["correct"]-row["first"], row["repaired"]-row["regressed"])
                self.assertEqual(row["hits"], sum(counts))
                self.assertEqual(row["probeTurns"][-1], 0)
                self.assertLessEqual(row["pushes"], g["budget"])
                self.assertEqual(sum(row["histogram"]), g["n"])
                self.assertEqual(g["n"]-row["histogram"][0], row["observed"])
                if "contrast" in row:
                    c = row["contrast"]
                    self.assertEqual(c["same"]+c["changed"], row["observed"])
                    self.assertEqual(c["same"]-c["wrongSame"]+c["correctChanged"], row["correct"])

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu(self):
        rng = torch.Generator().manual_seed(3907)
        actions = torch.rand(10, 16, 2, generator=rng)*1.8-.9
        bank = library().repeat(2, 1, 1, 1)
        p, v, goal = exam(10, 39910, 0)[0]
        with closing(GPU()) as gpu:
            for start in (16, 32, 48, 64):
                cpu = scores(p, v, goal, actions, bank, start, None)
                result = scores(p, v, goal, actions, bank, start, gpu)
                torch.testing.assert_close(cpu, result, atol=.0001, rtol=.0001)
            for w in range(5):
                op, wall = exam(16, 39101, w)
                cpu = play(self.models, op, wall, 3, 4)
                result = play(self.models, op, wall, 3, 4, gpu)
                torch.testing.assert_close(cpu["path"], result["path"])
        report = evaluate()
        for k in ("stats", "legacy"):
            self.assertEqual(report[k], self.data[k])


if __name__ == "__main__":
    unittest.main()
