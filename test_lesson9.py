"""第九课的重力估计、观测时序和配对执行。"""

import unittest
from unittest.mock import patch

import torch

from lesson5_world import ACTIONS, TARGET_RADIUS
from lesson7 import questions
from lesson8 import world
from lesson9 import advance, compare, correct, estimate, opening, reachable, replan
from physics import render


class LessonNineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pos, vel, cls.goals, _ = questions(16, 94001)
        cls.start = opening(pos, vel, cls.goals)

    def test_quadratic_fit_and_residual(self):
        t = torch.arange(5)
        g = torch.tensor([0., .12, .25])
        y = 15 - .8 * t + g[:, None] * t * (t + 1) / 2
        for n in (3, 4, 5):
            torch.testing.assert_close(estimate(y[:, :n]), g)
        paths = torch.zeros(3, 2, 5, 4, 2)
        adjusted = correct(paths, g)
        expected = g[:, None] * torch.tensor([2., 5., 9., 14.])
        torch.testing.assert_close(adjusted[..., 1], expected[:, None, None].expand(3, 2, 5, 4))
        self.assertFalse(adjusted[..., 0].any())
        self.assertFalse(paths.any())

    def test_observation_prefix(self):
        clean = compare(self.start, self.goals, 0., 4)
        with patch("lesson9.replan", wraps=replan) as observed:
            changed = compare(self.start, self.goals, .2, 6)
        observed.assert_called_once()
        images, goals = observed.call_args.args
        torch.testing.assert_close(images, render(changed["fixed"]["xy"][:, 3:8]))
        torch.testing.assert_close(goals, self.goals)
        torch.testing.assert_close(changed["estimates"][:, 0], clean["estimates"][:, 0])
        for i in range(3):
            torch.testing.assert_close(changed["estimates"][:, i], estimate(changed["y"][:, :i+3]))

        # +8 后才出现的重力不能改变此前的估计、预测或选定动作。
        late = compare(self.start, self.goals, .2, 8)
        torch.testing.assert_close(late["estimates"], clean["estimates"])
        for key in ("fixed", "adaptive"):
            for field in ("ids", "forecast"):
                torch.testing.assert_close(late[key][field], clean[key][field])
            torch.testing.assert_close(late[key]["xy"][:, :8], clean[key]["xy"][:, :8])
            self.assertFalse(torch.equal(late[key]["xy"][:, 8], clean[key]["xy"][:, 8]))

    def test_same_action_forecast(self):
        r = compare(self.start, self.goals, .2, 4)
        raw = r["fixed"]["forecast"]
        expected = raw.clone()
        expected[..., 1] += r["estimates"][:, -1:] * torch.tensor([2., 5., 9., 14.])
        torch.testing.assert_close(r["revised"], expected)
        actual = r["fixed"]["xy"][:, -1]
        for name, forecast in (("before", raw), ("after", expected)):
            torch.testing.assert_close(r[name], torch.linalg.norm(forecast[:, -1] - actual, dim=1))

    def test_execution_and_reachability(self):
        r = compare(self.start, self.goals, .2, 4)
        actions = torch.tensor(ACTIONS)
        path, vel = advance(self.start["path"][:, -1], self.start["velocity"],
                            actions[self.start["second"]["ids"]], .2, 4, 4)
        prefix = torch.cat((self.start["path"], path), dim=1)
        possible = reachable(r, self.goals, .2, 4)
        for key in ("fixed", "adaptive"):
            plan = r[key]
            torch.testing.assert_close(plan["xy"][:, :8], prefix)
            tail = world(path[:, -1], vel + actions[plan["ids"]], .2, 0)[:, :4]
            torch.testing.assert_close(plan["xy"][:, 8:], tail)
            hit = torch.linalg.norm(tail[:, -1] - self.goals, dim=1) <= TARGET_RADIUS
            torch.testing.assert_close(plan["hit"], hit)
            self.assertFalse((hit & ~possible).any())

        # 静止球四帧后不推可达 (16, 18)，最大推力也够不到 (3, 3)。
        case = dict(fixed=dict(xy=torch.full((2, 8, 2), 16.)), velocity=torch.zeros(2, 2))
        goals = torch.tensor([[16., 18.], [3., 3.]])
        self.assertEqual(reachable(case, goals, .2, 4).tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
