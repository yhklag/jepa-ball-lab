"""第三十九课。核对真实交点、帧内反射和批量轨迹，独立于策略与打分。"""
import unittest

import torch

import lesson38_world as previous
from lesson39_world import move

EMPTY = [0., 1., 0., 0., 0.]


class StructureWorldTest(unittest.TestCase):
    def test_previous_random_board(self):
        (p, v, _), old = previous.exam(256, 39801, 1, "cpu")
        single = torch.cat([old, torch.zeros(len(p), 2)], -1)
        wall = torch.stack([single, torch.tensor(EMPTY).expand_as(single)], 1)
        actual = move(p, 3*v, wall, 0)
        expected = previous.move(p, 3*v, old)
        self.assertTrue(expected[2].any())
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_gap_and_endpoints(self):
        wall = torch.tensor([[16., 8., 14., 0., 0.], [16., 18., 24., 0., 0.]])
        path, _, hits = move(torch.tensor([[15., 14.], [15., 16.], [15., 18.]]),
                             torch.tensor([2., 0.]), wall, 0)
        torch.testing.assert_close(path[:, 0, 0], torch.tensor([15., 17., 15.]))
        self.assertEqual(hits.tolist(), [True, False, True])

    def test_double_bounce(self):
        # 每第二帧回到中心，触板恰在帧末，不能在下一帧起点再次反弹。
        wall = torch.tensor([[20., 9., 19., 0., 0.], [12., 14., 22., 0., 0.]])
        p, v = torch.tensor([16., 16.]), torch.tensor([4., 0.])
        path, speed, hit = move(p, v, wall, 0)
        self.assertTrue(hit)
        torch.testing.assert_close(path[:, 0], torch.tensor([20., 16., 12., 16.]*4))
        torch.testing.assert_close(speed, v)
        torch.testing.assert_close(path, move(p, v, wall.flip(0), 0)[0])

    def test_tilt_and_tangent(self):
        wall = torch.tensor([[16., 9., 22., .5, 0.], EMPTY])
        v = torch.tensor([2., 0.])
        path, out, hit = move(torch.tensor([15., 16.]), v, wall, 0)
        # 半帧后到 (16,16)，法向速度反转，余下半帧按 (-1.2,1.6) 行进。
        self.assertTrue(hit)
        torch.testing.assert_close(path[0], torch.tensor([15.4, 16.8]))
        torch.testing.assert_close(path[1]-path[0], torch.tensor([-1.2, 1.6]))
        torch.testing.assert_close(out.norm(), v.norm())
        _, _, tangent = move(torch.tensor([16., 16.]), torch.tensor([.5, 1.]), wall, 0)
        self.assertFalse(tangent)

    def test_moving_crossing_time(self):
        # 第 16.5 帧有效区间为 [16.25, 18.25]。只看帧首或帧末都会判断错。
        wall = torch.tensor([[16., 8., 10., 0., .5], EMPTY])
        p = torch.tensor([[15.5, 16.1], [15.5, 16.3], [15.5, 18.25], [15.5, 18.4]])
        v = torch.tensor([1., 0.])
        path, _, hit = move(p, v, wall, 16)
        self.assertEqual(hit.tolist(), [False, True, True, False])
        torch.testing.assert_close(path[:, 0, 0], torch.tensor([16.5, 15.5, 15.5, 16.5]))
        self.assertFalse(move(p, v, wall, 0)[2].any())

    def test_broadcast(self):
        p = torch.tensor([[10., 16.], [22., 17.]])[:, None, None]
        v = torch.tensor([[1., 0.], [-.7, -.3], [0., .6]])[None, :, None]
        wall = torch.tensor([[[16., 8., 23., -.35, 0.], EMPTY],
                             [[12., 7., 19., 0., 0.], [20., 13., 25., 0., 0.]]])
        path, speed, hit = move(p, v, wall, 32)
        self.assertEqual(path.shape, (2, 3, 2, 16, 2))
        self.assertEqual(speed.shape, (2, 3, 2, 2))
        self.assertEqual(hit.shape, (2, 3, 2))
        for i, j, k in ((0, 1, 0), (1, 1, 1), (1, 2, 0)):
            single = move(p[i, 0, 0], v[0, j, 0], wall[k], 32)
            for many, one in zip((path, speed, hit), single):
                torch.testing.assert_close(many[i, j, k], one)


if __name__ == "__main__":
    unittest.main()
