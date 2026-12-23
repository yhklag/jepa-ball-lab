"""第 42 课。用解析边界和独立物理回放校验匀速反例。"""
import unittest

import torch

from lesson40_world import exam, move
from lesson41_sense import infer, measure
from lesson42_search import search
from physics import render


def contacts(*events):
    """只保留相遇帧，便于单独检验区间端点。每次在帧中点穿过 x=16。"""
    trace = torch.zeros(1, 80, 6)
    for frame, y, bounce in events:
        trace[0, frame] = torch.tensor([15.5, y, 1., 0., 15.5 if bounce else 16.5, bounce])
    state = dict(x=torch.tensor([[16.]]), located=trace[..., -1].bool().any(1))
    return search(trace, state)


class ContinuousSearch(unittest.TestCase):
    def test_gap_between_two_grid_speeds(self):
        # 下沿命中限定速度下界，上沿命中限定速度上界。每隔 0.001 取点会漏掉这段解。
        r = contacts((45, 9.4+.06546*45.5, 1), (65, 22.6+.06544*65.5, 1))
        self.assertTrue(r["exists"].item())
        (lo, hi), = r["intervals"][0]
        self.assertAlmostEqual(lo, .06544, places=6)
        self.assertAlmostEqual(hi, .06546, places=6)
        self.assertTrue(lo < r["example"][0, 3].item() < hi)

    def test_disjoint_speeds_after_pass(self):
        # y=16 穿过，只有沿任一方向远离初始位置超过 5.4 格才可能成立。
        r = contacts((3, 16., 1), (79, 16., 0))
        negative, positive = r["intervals"][0]
        self.assertAlmostEqual(negative[1], -5.4/79.5, places=6)
        self.assertAlmostEqual(positive[0], 5.4/79.5, places=6)
        self.assertEqual((negative[0], positive[1]), (-.095, .095))

    def test_common_endpoint_needed_for_all_events(self):
        # y2-y1=1.6，时间差 20。第二次从上方穿过要求速度严格大于 0.08。
        r = contacts((20, 11.4, 1), (40, 13., 0))
        (lo, hi), = r["intervals"][0]
        self.assertAlmostEqual(lo, .08, places=6)
        self.assertEqual(hi, .095)
        x, a, b, v, _, _, change = r["example"][0].tolist()
        self.assertEqual((x, change), (16., 0.))
        self.assertTrue(a <= 11.4-v*20.5 <= b)
        self.assertLess(13.-v*40.5, a)

    def test_not_located_and_inconsistent(self):
        unknown = contacts((20, 16., 0))
        impossible = contacts((2, 16., 1), (3, 16., 0))
        for r in (unknown, impossible):
            self.assertEqual(r["intervals"], [[]])
            self.assertFalse(r["exists"].item())
            self.assertFalse(r["example"].any())

    def test_frame_boundary_only_counts_once(self):
        p, v = torch.tensor([[5., 10.1]]), torch.tensor([[1., 0.]])
        action, delay = torch.zeros_like(v), torch.tensor([0])
        wall = torch.tensor([[16., 10., 22., -.075, 81., 81., 0.]])
        path = move(p, v, wall, 0, 16, action, delay)[0]
        trace = measure(p, v, render(path), action, delay)[2]
        r = search(trace, infer(trace, True))
        negative, positive = r["intervals"][0]
        self.assertEqual(negative, [-.095, -.062])
        self.assertAlmostEqual(positive[1], (10.1-9.4)/11, places=6)

    def test_replay_from_images(self):
        # 求解器只看画面和动作。真板速度及重放后球路仅在事后校验。
        for world in (1, 2, 4):
            n = 24
            (p, v, _), wall = exam(n, 42028, world)
            v[:, 0] = torch.linspace(1, 3.1, n)*torch.sign(v[:, 0])
            action, delay = torch.zeros_like(v), torch.zeros(n, dtype=torch.long)
            path = move(p, v, wall, 0, 80, action, delay)[0]
            trace = measure(p, v, render(path), action, delay)[2]
            state = infer(trace, True)
            r = search(trace, state)
            ok = r["exists"]
            self.assertTrue(ok.any())
            if world in (1, 2):
                self.assertTrue(torch.equal(ok, state["located"]))
                for i in ok.nonzero().flatten().tolist():
                    speed = float(wall[i, 3])
                    self.assertTrue(any(a <= speed <= b for a, b in r["intervals"][i]))
            alt = r["example"]
            self.assertTrue(((alt[ok, 1] >= 9.4) & (alt[ok, 1] <= 10.6)).all())
            self.assertTrue(((alt[ok, 2] >= 21.4) & (alt[ok, 2] <= 22.6)).all())
            replay = move(p, v, alt, 0, 80, action, delay)[0]
            torch.testing.assert_close(replay[ok], path[ok], atol=.0001, rtol=0)


if __name__ == "__main__":
    unittest.main()
