"""第四十五课。第二推只看开场，末推只看当前分支，两次后悔分开结算。"""
import unittest

import torch

import lesson44 as previous
from lesson36_world import LIMIT, judge
from lesson44_value import decide, load
from lesson45 import ROUTES, branch, outcomes, prepare


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 种子 3 的停顿与近速匀速共享开场。跨时取证这条路线能区分两次后悔。
        (p, v, _), w = previous.exam(1, 3, 4)
        cls.op = p.repeat(2, 1), v.repeat(2, 1), p.new_tensor([[7, 23], [7, 23]])
        cls.wall = torch.cat([w, previous.uniform(w)])
        truth = torch.tensor([4, 1 if cls.wall[1, 3] < 0 else 2])
        models, net = previous.interactive(), load()
        cls.inputs, cls.steps, scene = prepare(models, cls.op, cls.wall)
        results = [branch(models, net, cls.op, cls.wall, scene, s, None, truth) for s in cls.steps]
        cls.y = outcomes([selected for selected, _ in results])
        cls.branches = [details for _, details in results]
        x, prefix = previous.prepare(models, cls.op, cls.wall)
        cls.choice = decide(net, x)[-1]["choice"]
        cls.old = previous.replay(cls.op, cls.wall, prefix, cls.choice)

    def test_same_opening_same_candidates(self):
        path = self.old["path"]
        self.assertTrue(torch.equal(path[0, :16], path[1, :16]))
        self.assertFalse(torch.equal(path[0, 16:], path[1, 16:]))
        for k, x in self.inputs.items():
            self.assertTrue(torch.equal(x[0], x[1]), k)
        self.assertEqual(len(self.steps), len(ROUTES))
        for s in self.steps:
            for k in ("action", "at", "gain"):
                self.assertTrue(torch.equal(s[k][0], s[k][1]), k)

    def test_frozen_lesson44(self):
        logs, d, _ = self.branches[0]
        self.assertTrue(torch.equal(d["choice"], self.choice))
        for row, choice in enumerate(self.choice.tolist()):
            actual = logs[choice]
            for a, b in zip(actual["steps"], self.old["steps"], strict=True):
                self.assertEqual(a["decided"], b["decided"])
                for k in ("at", "action", "stop"):
                    self.assertTrue(torch.equal(a[k][row], b[k][row]), k)
            for k in ("path", "kind", "hit", "hitAt"):
                self.assertTrue(torch.equal(actual[k][row], self.old[k][row]), k)

    def test_independent_branches_and_budget(self):
        middle = []
        for s, (logs, _, _) in zip(self.steps, self.branches, strict=True):
            self.assertEqual(len(logs), 3)
            middle.append(logs[0]["path"][:, 16:48])
            for r in logs:
                self.assertEqual(r["path"].shape, (2, 80, 2))
                self.assertTrue((r["frames"] == 80).all())
                self.assertTrue(torch.equal(r["path"][:, :16], self.old["path"][:, :16]))
                self.assertTrue(torch.equal(r["path"][:, 16:48], middle[-1]))
                for k in ("at", "action"):
                    self.assertTrue(torch.equal(r["steps"][1][k], s[k]))
                for start, step in zip((0, 16, 48), r["steps"], strict=True):
                    self.assertEqual(step["decided"], start)
                    for at in step["at"].tolist():
                        self.assertIn(at-start, range(17) if start else (0,))
                    self.assertLessEqual(float(step["action"].norm(dim=1).max()), LIMIT+1e-5)
                track, _ = previous.counterfactual(self.op, self.wall, r)
                self.assertTrue(torch.equal(track, r["path"]))
                hit, at = judge(track, self.op[2])
                self.assertTrue(torch.equal(hit, r["hit"]))
                self.assertTrue(torch.equal(hit.long()*at, r["hitAt"]))
        self.assertFalse(torch.equal(middle[0], middle[2]))
        self.assertFalse(torch.equal(self.y["last"][:, 0], self.y["last"][:, 2]))

    def test_two_regrets(self):
        earned = []
        for i, (_, d, labels) in enumerate(self.branches):
            choice = d["choice"]
            self.assertTrue(torch.equal(self.y["last"][:, i], choice))
            scores = .85*labels["strict"].float()+.15*labels["hit"].float()
            actual = scores[torch.arange(len(choice)), choice]
            earned.append(actual)
            torch.testing.assert_close(self.y["lateRegret"][:, i], scores.amax(1)-actual)
        # 第二推只比较冻结控制器实际选中的三条终局，不能替它事后挑末推。
        reward = torch.stack(earned, 1)
        torch.testing.assert_close(self.y["reward"], reward)
        torch.testing.assert_close(self.y["regret"], reward.amax(1, keepdim=True)-reward)
        self.assertTrue((self.y["lateRegret"] > 0).any())
        self.assertFalse(torch.equal(self.y["lateRegret"], self.y["regret"]))


if __name__ == "__main__":
    unittest.main()
