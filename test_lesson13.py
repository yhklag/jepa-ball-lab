"""第十三课的隐藏运动、规律辨识与独立验证。"""

import math
import unittest
from unittest.mock import patch

import torch

import lesson13 as lab
from lesson3 import generator
from lesson5 import history, openings
from lesson13_world import turning
from physics import FUTURE, RADIUS, render


class LessonThirteenTests(unittest.TestCase):
    def test_turn_angle_and_speed(self):
        pos = torch.tensor([[16., 16.]])
        vel = torch.tensor([[.75, 0.]])
        push = torch.tensor([[.25, 0.]])
        # 每帧先转向再移动，推力只施加一次。无碰撞时逐帧位移是单位向量。
        for angle in (-.15, .15):
            xy = turning(pos, vel, push, angle)
            steps = torch.diff(torch.cat((pos[:, None], xy), 1), dim=1)
            phase = torch.arange(1, FUTURE + 1) * angle
            torch.testing.assert_close(steps[0], torch.stack((phase.cos(), phase.sin()), 1))
            torch.testing.assert_close(steps.norm(dim=-1), torch.ones(1, FUTURE))

    def test_reflection_before_next_turn(self):
        # 第一步转到 (1.5, 0.5)，越过右边界 1 像素。反弹后再转到 (-0.5, -1.5)。
        pos = torch.tensor([[29.9, 12.]])
        vel = torch.tensor([[.5, -1.5]])
        xy = turning(pos, vel, torch.zeros_like(vel), math.pi / 2)
        torch.testing.assert_close(xy[0, :2], torch.tensor([[29.4, 12.5], [28.9, 11.]]))

    def test_reject_requires_all_five_failures(self):
        limits = torch.tensor([.1, .2, .3, .4, .5])
        with patch.object(lab, "thresholds", return_value=limits):
            self.assertTrue(lab.reject(limits + .01))
            for i in range(len(limits)):
                scores = limits + .01
                scores[i] = limits[i]
                self.assertFalse(lab.reject(scores))

    def test_propose_can_identify_a_different_law(self):
        # 另造解析解。每帧 vx 增加 0.08，vy 乘 0.88，全程没有转向项。
        pos, vel = openings(32, generator(13010))
        t = torch.arange(1, lab.PREFIX + 1)
        dx = vel[:, :1] * t + .04 * t * (t + 1)
        dy = vel[:, 1:] * (.88/.12) * (1 - .88**t)
        xy = pos[:, None] + torch.stack((dx, dy), -1)
        laws, scores = lab.propose((pos, vel, xy))
        expected = torch.zeros_like(laws[0])
        expected[0, 0], expected[4, 1] = .08, -.12
        torch.testing.assert_close(laws[0], expected, rtol=0, atol=1e-4)
        self.assertLess(scores[0].item(), 1e-4)

    def test_design_uses_only_observed_images_and_candidates(self):
        pos, vel = openings(32, generator(13011))
        push = vel * .5
        past = render(history(pos, vel))
        future = render(turning(pos, vel, push, -.15))
        observations = lab.observation(past, push, future)
        future[:, lab.PREFIX:] = 0
        torch.testing.assert_close(lab.observation(past, push, future), observations)
        # 未选择推力前不能调用隐藏世界，按三个预测落点的最小两两距离挑动作。
        with patch.object(lab, "turning", side_effect=AssertionError):
            laws, _ = lab.propose(observations)
            paths, gaps, action = lab.design(past[:1], laws)
        self.assertEqual(len(gaps), len(lab.ACTIONS))
        # 用已知角度核对从像素估计的速度增量，允许质心读数误差。
        c, s = math.cos(-.15) - 1, math.sin(-.15)
        torch.testing.assert_close(laws[0, 3:5], torch.tensor([[c, s], [-s, c]]), atol=.01, rtol=0)
        expected = torch.stack([torch.pdist(p).min() for p in paths[:, :, -1].transpose(0, 1)])
        torch.testing.assert_close(gaps, expected)
        self.assertEqual(action, int(expected.argmax()))

    def test_admission_requires_absolute_and_relative_improvement(self):
        old = [8., 6., 2., 9., 7.]
        self.assertTrue(lab.admissible(.99, old))
        self.assertFalse(lab.admissible(1., old))
        self.assertFalse(lab.admissible(RADIUS, [5.] * 5))
        for invalid in (math.inf, -math.inf, math.nan):
            self.assertFalse(lab.admissible(invalid, old))
            self.assertFalse(lab.admissible(.5, [8., invalid, 2., 9., 7.]))

    def test_blind_experiments_only_observe_selected_actions(self):
        calls = []

        def watch(pos, vel, push):
            calls.append(push)
            return render(turning(pos, vel, push, .15))

        # 另设转角，禁止探索程序按种子读取答案。
        with patch.object(lab, "secret", side_effect=AssertionError):
            result, _ = lab.investigate(watch, 73)
        self.assertTrue(result["alarm"])
        self.assertAlmostEqual(result["rotation"], math.degrees(.15), delta=.25)
        records = result["active"] + result["random"]
        self.assertEqual([len(p) for p in calls], [8, 1, 1, 1, 1])
        for row, push in zip(records, calls[1:]):
            torch.testing.assert_close(push[0], torch.tensor(lab.ACTIONS[row["action"]]))
        for a, b in zip(result["active"], result["random"]):
            self.assertEqual(a["past"], b["past"])
            self.assertEqual(a["gap"][a["action"]], max(a["gap"]))

    def test_known_world_stops_before_fitting(self):
        with patch.object(lab, "propose", side_effect=AssertionError):
            result, estimates = lab.investigate(
                lambda *args: render(lab.execute(*args, lab.RULES["old"])), 73)
        self.assertFalse(result["alarm"])
        self.assertFalse(estimates)


if __name__ == "__main__":
    unittest.main()
