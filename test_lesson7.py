"""第七课的分歧、风险排序和事后误差检验。"""

import math
import unittest

import torch

from lesson5_world import SCENES
from lesson7 import bins, rank, run_scene


class LessonSevenTests(unittest.TestCase):
    def test_rms_changes_choice(self):
        # 动作 0 的平均落点正中靶心，三个成员到均值的距离分别是 5、5、0。
        ends = torch.tensor([[[[3., 4.], [-3., -4.], [0., 0.]], [[3., 0.]] * 3]])
        goals = torch.zeros(1, 2)
        bold, gap, spread = rank(ends, goals, 0)
        self.assertEqual(gap.tolist(), [[0., 3.]])
        torch.testing.assert_close(spread, torch.tensor([[math.sqrt(50 / 3), 0.]]))
        self.assertEqual(bold.item(), 0)
        self.assertEqual(rank(ends, goals, 1)[0].item(), 1)

    def test_consensus_can_be_wrong(self):
        # 全体预测落在 (3, 4)，实际落在靶心。命中了目标，预测仍然错了 5 像素。
        ends = torch.tensor([[[[3., 4.]] * 5]])
        actual = torch.zeros(1, 2)
        _, _, spread = rank(ends, actual, 1)
        self.assertEqual(spread.item(), 0.)
        error = torch.linalg.norm(ends[:, 0].mean(1) - actual, dim=1)
        result = dict(spread=spread[:, 0], error=error, hit=torch.tensor([True]))
        low, middle, high = bins(result, torch.tensor([.5, 1.]))
        self.assertEqual(low, dict(n=1, wrong=1, error=5.))
        self.assertEqual(middle, dict(n=0, wrong=0, error=None))
        self.assertEqual(middle, high)

    def test_zero_risk_and_members(self):
        trial = run_scene(0, SCENES[0][2], 5, 2, 1., 0)
        self.assertEqual(trial["bold"], trial["safe"])
        for p in trial["bold"]["plans"]:
            ends = torch.tensor(p["ends"])
            self.assertEqual(ends.shape, (5, 2))
            self.assertEqual(len(torch.unique(ends, dim=0)), 5)
            torch.testing.assert_close(ends.mean(0), torch.tensor(p["forecast"][-1]))

    def test_late_impulse_unseen(self):
        goal = SCENES[0][2]
        clean = run_scene(0, goal, 9, 2, 0., 1)
        shaken = run_scene(0, goal, 9, 2, 1., 1)
        for key in ("bold", "safe"):
            trial = shaken[key]
            self.assertEqual([p["t"] for p in trial["plans"]], [0, 4, 8])
            self.assertEqual(trial["plans"], clean[key]["plans"])
            self.assertEqual(trial["xy"][:9], clean[key]["xy"][:9])
            self.assertNotEqual(trial["xy"][9], clean[key]["xy"][9])
            guess = trial["plans"][-1]["forecast"][-1]
            self.assertAlmostEqual(trial["error"], math.dist(guess, trial["xy"][-1]), places=5)


if __name__ == "__main__":
    unittest.main()
