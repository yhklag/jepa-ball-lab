"""第四十四课。路线共享观察，反事实回放只影响裁判。"""
from contextlib import closing
import os
import unittest

import torch

from lesson36_world import LIMIT, judge, limit
from lesson41_eval import grid_check
from lesson43 import counterfactual, exam, interactive, play, uniform
from lesson43_plan import GPU, forecast
from lesson44 import ROUTES, prepare, referee, replay


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 种子 3 与配对匀速的球路在第 57 帧才分开。种子 48 验证旧策略改去进球。
        (p, v, _), w = exam(1, 3, 4)
        (p2, v2, _), w2 = exam(1, 48, 4)
        cls.op = torch.cat([p, p, p2]), torch.cat([v, v, v2]), p.new_tensor([[7, 23], [7, 23], [24, 18]])
        cls.wall = torch.cat([w, uniform(w), w2])
        cls.truth = torch.tensor([4, 1 if cls.wall[1, 3] < 0 else 2, 4])
        models = interactive()
        cls.inputs, cls.prefix = prepare(models, cls.op, cls.wall)
        cls.logs = [replay(cls.op, cls.wall, cls.prefix, i) for i in range(len(ROUTES))]
        cls.old = play(models, cls.op, cls.wall, 3)

    def test_same_observations_same_options(self):
        track = self.old["path"]
        self.assertTrue(torch.equal(track[0, :48], track[1, :48]))
        self.assertFalse(torch.equal(track[0, 48:], track[1, 48:]))
        for key, x in self.inputs.items():
            self.assertTrue(torch.equal(x[0], x[1]), key)
        for r in self.logs:
            self.assertTrue(torch.equal(r["path"][:, :48], track[:, :48]))
            last = r["steps"][-1]
            for k in ("action", "at"):
                self.assertTrue(torch.equal(last[k][0], last[k][1]))

    def test_original_controller(self):
        selected = self.inputs["baseline"]
        self.assertEqual(set(selected.tolist()), {0, 2})
        actual = replay(self.op, self.wall, self.prefix, selected)
        for a, b in zip(actual["steps"], self.old["steps"], strict=True):
            self.assertEqual(a["decided"], b["decided"])
            for key in ("at", "action", "stop"):
                self.assertTrue(torch.equal(a[key], b[key]), key)
        for key in ("path", "kind", "hit", "hitAt"):
            self.assertTrue(torch.equal(actual[key], self.old[key]), key)

    def test_budget_and_route_replay(self):
        for route, r in enumerate(self.logs):
            self.assertEqual(r["path"].shape, (3, 80, 2))
            self.assertTrue((r["frames"] == 80).all())
            for start, step in zip((0, 16, 48), r["steps"], strict=True):
                self.assertEqual(step["decided"], start)
                for at in step["at"].tolist():
                    allowed = range(17) if start == 48 and route == 1 else (0, 4, 8, 12, 16)
                    self.assertIn(at-start, allowed if start else (0,))
                self.assertLessEqual(float(step["action"].norm(dim=1).max()), LIMIT+1e-5)
            route, diff = counterfactual(self.op, self.wall, r)
            self.assertFalse(diff.any())
            hit, at = judge(route, self.op[2])
            self.assertTrue(torch.equal(hit, r["hit"]))
            self.assertTrue(torch.equal(hit.long()*at, r["hitAt"]))
        # 重选一条已结算的路线，确认其他副本未污染公共分支点。
        again = replay(self.op, self.wall, self.prefix, 1)
        self.assertTrue(torch.equal(again["path"], self.logs[1]["path"]))

    def test_reward_and_regret_across_routes(self):
        y = referee(self.op, self.wall, self.truth, self.logs)
        rewards = []
        for i, r in enumerate(self.logs):
            end = r["reads"][-1]
            split = counterfactual(self.op, uniform(self.wall), r)[1] > 0
            passed = ((self.truth == 4) & (r["kind"] == 4) & end["located"] &
                      ~end["exists"] & ~end["exists42"] & split & grid_check(self.op, self.wall, r))
            self.assertTrue(torch.equal(passed, y["strict"][:, i]))
            rewards.append(.85*passed.float()+.15*r["hit"].float())
        expected = torch.stack(rewards, dim=1)
        torch.testing.assert_close(y["reward"], expected)
        self.assertTrue(y["strict"].any())
        self.assertTrue(y["regret"].max() > 0)
        torch.testing.assert_close(y["regret"], expected.max(dim=1, keepdim=True).values-expected)


class TimingTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu_forecast_with_17_slots(self):
        rng = torch.Generator().manual_seed(44306)
        actions = limit(2.8*torch.rand(3, 8, 2, generator=rng)-1.4)
        op, pause = exam(3, 44306, 4)
        packed = torch.zeros(3, 4, 24)
        packed[..., :7] = torch.stack([pause, pause, uniform(pause), exam(3, 44306, 3)[1]], 1)
        packed[:, 1, 3] *= -1
        # 同一批冲量依次等待 0 到 16 帧。每隔四帧取样应复现上课五档。
        fine = actions.repeat(1, 17, 1)
        cpu = forecast(*op, packed, fine, 48, None, slots=17)
        coarse = forecast(*op, packed, actions.repeat(1, 5, 1), 48, None)
        slots = cpu.unflatten(1, (17, 8))
        self.assertFalse(torch.equal(slots[:, 0], slots[:, 1]))
        torch.testing.assert_close(slots[:, ::4].flatten(1, 2), coarse)
        with closing(GPU()) as gpu:
            actual = forecast(*op, packed, fine, 48, gpu, slots=17)
        torch.testing.assert_close(actual[..., 0], cpu[..., 0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(actual[..., 1:3], cpu[..., 1:3], atol=0, rtol=0)
        torch.testing.assert_close(actual[..., 3], cpu[..., 3], atol=2e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
