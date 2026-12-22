"""第三十六课。独立核对推力、碰撞、连续入圈及动作可见信息。"""
import unittest

import torch

from lesson36 import Controller, centers, decide, play
from lesson36_world import advance, judge, limit, scene
from model import BallJEPA
from physics import render


class ControlWorldTest(unittest.TestCase):
    def test_impulse_norm_and_forces(self):
        pushes = torch.tensor([[0., 0.], [.6, -.8], [3., -4.]])
        torch.testing.assert_close(limit(pushes), torch.tensor([[0., 0.], [.6, -.8], [.84, -1.12]]))
        p, v = torch.tensor([[10., 16.]]), pushes[1:2]
        for world, expected in [(0, [.6, -.8]), (2, [.552, -.736]), (3, [.6, -.755])]:
            point, speed = advance(p, v, world)
            torch.testing.assert_close(speed, torch.tensor([expected]))
            torch.testing.assert_close(point, p+torch.tensor([expected]))
        # 限制的是单次冲量，不能把冲量叠加后的总速度截短。
        point, speed = advance(p, v+limit(pushes[2:]), 0)
        torch.testing.assert_close(speed, torch.tensor([[1.44, -1.92]]))
        torch.testing.assert_close(point, p+speed)

    def test_wall_crossing_time(self):
        # 第一行穿板时 y=9，第二行穿板时 y=8，尽管它们的帧末 y 都在板内。
        p = torch.tensor([[15., 8.], [15., 6.], [17., 23.], [15., 16.], [16., 15.]])
        v = torch.tensor([[2., 2.], [2., 4.], [-2., 0.], [1., 0.], [0., 1.]])
        pos, speed = advance(p, v, 4)
        torch.testing.assert_close(pos, torch.tensor([[15., 10.], [17., 10.], [17., 23.],
                                                      [16., 16.], [16., 16.]]))
        torch.testing.assert_close(speed[:, 0], torch.tensor([-2., 2., 2., -1., 0.]))
        torch.testing.assert_close(speed[:, 1], v[:, 1])

    def test_streak_across_decisions(self):
        path = torch.full((5, 48, 2), 10.)
        goal = torch.tensor([[16., 16.]]).expand(5, 2)
        for row, start, stop in [(0, 0, 4), (1, 14, 17), (2, 15, 18), (3, 45, 48),
                                 (4, 14, 16), (4, 17, 19)]:
            path[row, start:stop] = torch.tensor([19., 16.])
        hit, frames = judge(path, goal)
        self.assertEqual(hit.tolist(), [True, True, True, True, False])
        self.assertEqual(frames.tolist(), [3, 17, 18, 48, 48])

    def test_geometry_reads_pixels(self):
        past = torch.tensor([[[10., 16.], [11., 16.], [12., 16.], [13., 16.]]])
        images = render(past)
        torch.testing.assert_close(centers(images), past)
        push = decide(None, None, images, render(torch.tensor([[20., 23.]])))
        torch.testing.assert_close(push, torch.tensor([[-.5, .5]]))

    def test_hidden_world_cannot_change_first_push(self):
        p, v, goal = scene(8, 47, 0)
        with torch.random.fork_rng(devices=[]):
            encoder, net = BallJEPA().eval(), Controller(True).eval()
        for policy in (net, None):
            first = play(encoder, policy, (p, v), goal, 0)["actions"][:, 0]
            for world in (2, 3, 4):
                actual = play(encoder, policy, (p, v), goal, world)
                self.assertTrue(torch.equal(actual["actions"][:, 0], first))

    def test_goal_swap_and_blind_judge(self):
        p, v, right = scene(16, 23, 5)
        left = right.clone()
        left[:, 0] = 32-right[:, 0]
        a = play(None, None, (p, v), left, 5)
        b = play(None, None, (p, v), right, 5)
        wrong = play(None, None, (p, v), left, 5, shown=right)
        self.assertTrue((a["actions"][:, 0, 0] < 0).all())
        self.assertTrue((b["actions"][:, 0, 0] > 0).all())
        self.assertTrue(a["hit"].all() and b["hit"].all())
        for key in ("actions", "path"):
            self.assertTrue(torch.equal(wrong[key], b[key]))
        self.assertFalse(wrong["hit"].any())


if __name__ == "__main__":
    unittest.main()
