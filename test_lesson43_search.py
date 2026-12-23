"""第四十三课。联合反例的横坐标交集、速度区间、几何变化和独立重放。"""
import unittest

import torch

from lesson40 import uniform
from lesson40_world import exam, move
from lesson41_sense import infer, measure
from lesson42_search import search as fixed_search
from lesson43_search import search
from physics import render


def grazing(margin):
    trace = torch.zeros(1, 80, 6)
    # 首次命中排除负速度。第二次擦过上沿，横坐标向右移一点，过线高度也会变。
    trace[0, 20] = torch.tensor([15.5, 23., 1., 0., 15.5, 1.])
    trace[0, 79] = torch.tensor([15.95, 9.4+.062*79.5-1-margin, .1, 2., 15.95, 1.])
    return trace, dict(located=torch.tensor([True]), x=torch.tensor([[16.]]))


class JointSearch(unittest.TestCase):
    def test_horizontal_uncertainty_can_rescue_a_rival(self):
        trace, state = grazing(.00009)
        self.assertFalse(fixed_search(trace, state)["exists"].item())
        r = search(trace, state)
        self.assertTrue(r["exists"].item())
        self.assertFalse(r["uncertain"].item())
        x, top, bottom, speed, *_ = r["example"][0].tolist()
        self.assertGreater(x, 16.)
        for i in (20, 79):
            px, py, vx, vy = trace[0, i, :4].tolist()
            dt = (x-px)/vx
            self.assertTrue(top <= py+vy*dt-speed*(i+dt) <= bottom)

    def test_boundary_and_impossibility_are_distinct(self):
        borderline = search(*grazing(.0003))
        self.assertTrue(borderline["exists"].item())
        self.assertTrue(borderline["uncertain"].item())
        self.assertFalse(borderline["rivals"].any())
        impossible = search(*grazing(.0005))
        self.assertFalse(impossible["exists"].item())
        self.assertFalse(impossible["uncertain"].item())

    def test_inconsistent_hit_positions_are_unknown(self):
        trace, state = grazing(0.)
        trace[0, 20, 4] += .1
        r = search(trace, state)
        self.assertTrue(r["uncertain"].item())
        self.assertTrue(r["exists"].item())
        self.assertFalse(r["example"].any())

    def test_before_localization(self):
        trace = torch.zeros(1, 16, 6)
        trace[0, 7] = torch.tensor([15.5, 16., 1., 0., 16.5, 0.])
        r = search(trace, dict(located=torch.tensor([False])))
        self.assertEqual(r["intervals"], [[]])
        self.assertTrue(r["exists"].item())
        xs = r["rivals"][0, :, 0]
        self.assertTrue((xs < 15).any() and (xs > 17).any())
        self.assertFalse(((xs >= 15.5) & (xs <= 16.5)).any())

    def test_reflection_first_visible_in_next_frame(self):
        p, v = torch.tensor([[5., 10.1]]), torch.tensor([[1., 0.]])
        action, delay = torch.zeros_like(v), torch.tensor([0])
        for x in (15.9995, 15.9999, 16., 16.0001):
            wall = torch.tensor([[x, 10., 22., -.075, 81., 81., 0.]])
            path = move(p, v, wall, 0, 16, action, delay)[0]
            trace = measure(p, v, render(path), action, delay)[2]
            before = trace.clone()
            r = search(trace, infer(trace, True))
            torch.testing.assert_close(trace, before)
            left, right = r["xrange"][0].tolist()
            self.assertTrue(left <= x <= right)
            self.assertTrue(any(a <= -.075 <= b for a, b in r["intervals"][0]))

    def test_replay_all_rivals_on_uniform_worlds(self):
        n = 36
        for world in (1, 2, 4):
            (p, v, _), wall = exam(n, 43028, world)
            if world == 4:
                wall = uniform(wall)
            action = torch.zeros_like(v)
            action[:, 0] = torch.sign(16-p[:, 0])*1.4
            delay = torch.zeros(n, dtype=torch.long)
            path = move(p, v, wall, 0, 80, action, delay)[0]
            trace = measure(p, v, render(path), action, delay)[2]
            state = infer(trace, True)
            r = search(trace, state)
            self.assertTrue(r["exists"].all())
            observed = state["located"]
            self.assertTrue(observed.any())
            for i in observed.nonzero().flatten().tolist():
                self.assertTrue(r["xrange"][i, 0] <= wall[i, 0] <= r["xrange"][i, 1])
                speed = float(wall[i, 3])
                self.assertTrue(any(a-1e-8 <= speed <= b+1e-8 for a, b in r["intervals"][i]))
            rivals = r["rivals"]
            self.assertEqual(rivals.shape, (n, 16, 7))
            self.assertTrue((rivals[observed, :, 1:4].std(dim=1) > 0).all())
            replay = move(p[:, None], v[:, None], rivals, 0, 80, action[:, None], delay[:, None])[0]
            torch.testing.assert_close(replay[observed], path[:, None].expand_as(replay)[observed],
                                       atol=.0001, rtol=0)


if __name__ == "__main__":
    unittest.main()
