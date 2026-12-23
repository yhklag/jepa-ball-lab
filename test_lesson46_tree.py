"""第四十六课。检查同一开场的决策前缀、完整动作树和上课实录。"""
import json
import unittest

import torch

from lesson36_world import LIMIT, judge
from lesson44 import counterfactual, exam, interactive, uniform
from lesson45 import REPORT
from lesson46 import frozen, tree


class TreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        demo = json.loads(REPORT.read_text("utf8"))
        cls.old = demo["plays"][3]
        (p, v, _), w = exam(1, demo["seed"], demo["world"])
        cls.op = p.repeat(2, 1), v.repeat(2, 1), p.new_tensor([demo["goal"]]*2)
        cls.wall = torch.cat([w, uniform(w)])
        truth = torch.tensor([4, 1 if cls.wall[1, 3] < 0 else 2])

        def policy(stage, x, old):
            # 同时追踪冻结控制器与只按当前特征第一项选路的对照。
            score = x[..., 0]
            return torch.stack([old, score.argmax(1)], 1), score

        cls.data, cls.logs = tree(interactive(), frozen(), cls.op, cls.wall, truth,
                                  policy=policy, detail=True)

    def test_same_observation_same_decision(self):
        seen = [0, 0, 0]
        for i, branches in enumerate(self.logs):
            for j, ends in enumerate(branches):
                for r in ends:
                    for stage, t in enumerate((0, 16, 48)):
                        if not torch.equal(r["path"][0, :t], r["path"][1, :t]):
                            break
                        seen[stage] += 1
                        prefix = (i, j)[:stage]
                        for k in ("x", "c"):
                            a = self.data[f"{k}{stage}"]
                            self.assertTrue(torch.equal(a[(0, *prefix)], a[(1, *prefix)]))
                        for k in ("action", "at"):
                            a = r["steps"][stage][k]
                            self.assertTrue(torch.equal(a[0], a[1]))
        # 必须确实遇到过相同的第48帧观察，也要有已分开的配对。
        self.assertEqual(seen[0], 18)
        self.assertGreater(seen[2], 0)
        self.assertLess(seen[2], seen[0])

    def test_full_tree_budget_and_replay(self):
        self.assertEqual(self.data["strict"].shape, (2, 2, 3, 3))
        self.assertFalse(self.data["strict"][1].any())
        self.assertEqual(len(self.logs), 2)
        for i, branches in enumerate(self.logs):
            self.assertEqual(len(branches), 3)
            for j, ends in enumerate(branches):
                self.assertEqual(len(ends), 3)
                for k, r in enumerate(ends):
                    self.assertEqual(r["path"].shape, (2, 80, 2))
                    self.assertTrue((r["frames"] == 80).all())
                    self.assertTrue(torch.equal(r["path"][:, :16], branches[0][0]["path"][:, :16]))
                    self.assertTrue(torch.equal(r["path"][:, :48], ends[0]["path"][:, :48]))
                    for t, s in zip((0, 16, 48), r["steps"], strict=True):
                        self.assertEqual(s["decided"], t)
                        for at in s["at"].tolist():
                            self.assertIn(at-t, range(17) if t else (0,))
                        self.assertLessEqual(float(s["action"].norm(dim=1).max()), LIMIT+1e-5)
                    track, _ = counterfactual(self.op, self.wall, r)
                    self.assertTrue(torch.equal(track, r["path"]))
                    hit, at = judge(track, self.op[2])
                    self.assertTrue(torch.equal(hit, r["hit"]))
                    self.assertTrue(torch.equal(hit.long()*at, r["hitAt"]))
                    for key in ("kind", "hit"):
                        self.assertTrue(torch.equal(self.data[key][:, i, j, k], r[key]))

    def test_lesson45_recording(self):
        i = int(self.data["c0"][0, 0])
        j = int(self.data["c1"][0, i, 0])
        k = int(self.data["c2"][0, i, j, 0])
        self.assertEqual([i, j, k], [0]+[s["choice"] for s in self.old["steps"][1:]])
        actual = self.logs[i][j][k]
        for a, b in zip(actual["steps"], self.old["steps"], strict=True):
            self.assertEqual(a["decided"], b["decided"])
            for key in ("at", "action", "stop"):
                self.assertEqual(a[key][0].tolist(), b[key])
        for key in ("path", "kind", "hit", "hitAt", "frames"):
            self.assertEqual(actual[key][0].tolist(), self.old[key])


if __name__ == "__main__":
    unittest.main()
