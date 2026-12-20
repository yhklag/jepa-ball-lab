"""第十四课的隐藏运动、变量扩展与配对实验。"""

import unittest
from unittest.mock import patch

import torch

import lesson14 as lab
from lesson3 import generator
from lesson5 import openings
from lesson13 import TERMS
from lesson14_world import bend
from physics import FUTURE


class LessonFourteenTests(unittest.TestCase):
    def test_one_push_and_opposite_directions(self):
        pos = torch.full((4, 2), 16.)
        u = torch.tensor([.5, -.5, 1., -1.])[:, None]
        t = torch.arange(1, FUTURE + 1)
        for axis, k in ((0, .125), (1, -.125)):
            vel = torch.zeros_like(pos)
            vel[:, axis] = u[:, 0] / 2
            xy = bend(pos, vel, vel.clone(), axis, k)
            # 推力只在开头加一次，正反向的横向偏移相同，速度翻倍时偏移变成四倍。
            torch.testing.assert_close(xy[..., axis], 16 + u * t)
            torch.testing.assert_close(xy[..., 1 - axis], 16 + k * u.square() * t * (t + 1) / 2)

    def test_corner_bounce_and_symbolic_rollout(self):
        pos = torch.tensor([[29.9, 30.15]])
        vel = torch.tensor([[1., .625]])
        push = torch.zeros_like(pos)
        xy = bend(pos, vel, push, 0, .125)
        # 第一步越过两面墙，反弹后纵向速度由 −0.75 增加到 −0.625。
        torch.testing.assert_close(xy[0, :2], torch.tensor([[29.9, 29.9], [28.9, 29.275]]))
        terms = lab.library(2)
        w = torch.zeros(len(TERMS) + len(terms), 2)
        w[len(TERMS) + terms.index((3, 3)), 1] = .125
        torch.testing.assert_close(lab.simulate(pos, vel, push, w, terms), xy)

    def test_library_growth_keeps_old_terms_without_duplicates(self):
        self.assertEqual(lab.library(1), [])
        pairs, cubic = lab.library(2), lab.library(3)
        self.assertEqual((len(pairs), len(cubic)), (10, 30))
        self.assertEqual(cubic[:10], pairs)
        self.assertEqual(len({tuple(sorted(term)) for term in cubic}), 30)
        for i, term in enumerate(cubic):
            self.assertEqual(len(term), 2 if i < 10 else 3)
            self.assertTrue(set(term) <= {1, 2, 3, 4})

    def test_fit_finds_unrelated_products(self):
        # 独立生成 Δvy = 0.12 vx vy 和 0.12 vx² vy，检查能否发现不同阶的交叉项。
        pos, vel = openings(32, generator(14010))
        vx, vy = vel.split(1, dim=1)
        t = torch.arange(1, 5)
        for term, count in (((3, 4), 153), ((3, 3, 4), 703)):
            dy = vy * (1 + .12 * vx ** (len(term) - 1)) ** t
            xy = pos[:, None] + torch.stack((vx * t, dy.cumsum(1)), -1)
            data = pos, vel, xy
            old, _ = lab.fit(data, [])
            self.assertEqual(old.shape, (28, 7, 2))
            terms = lab.library(len(term))
            laws, _ = lab.fit(data, terms)
            self.assertEqual(len(laws), count)
            expected = torch.zeros_like(laws[0])
            expected[len(TERMS) + terms.index(term), 1] = .12
            torch.testing.assert_close(laws[0], expected, rtol=0, atol=1e-4)

    def test_old_terms_cancel_in_paired_contrast(self):
        weights = torch.randn(len(TERMS), 2, generator=generator(14011)) * .1
        gaps, _ = lab.design(weights, [])
        torch.testing.assert_close(gaps, torch.zeros(8), rtol=0, atol=3e-6)

    def test_experiment_chooses_most_informative_axis(self):
        terms = lab.library(2)
        theta = torch.arange(8) * torch.pi / 8
        for axis, component in enumerate((theta.cos(), theta.sin())):
            weights = torch.zeros(len(TERMS) + len(terms), 2)
            weights[len(TERMS) + terms.index((3 + axis, 3 + axis)), 1 - axis] = -.12
            gaps, best = lab.design(weights, terms)
            expected = .12 * (1.4**2 - .7**2) * component.square()
            torch.testing.assert_close(gaps, expected, rtol=0, atol=3e-6)
            self.assertEqual(best, 4 * axis)

    def test_blind_search_stops_or_expands_as_needed(self):
        calls = []

        def watch(*args):
            calls.append(len(args[0]))
            return lab.render(bend(*args, 1, -.145))

        with patch.object(lab, "secret", side_effect=AssertionError):
            result, _ = lab.explore(watch, 73)
        self.assertEqual(calls, [16, 16, 4, 4, 48])
        self.assertEqual(result["levels"][0]["passed"], 0)
        self.assertEqual(list(result["levels"][1]["weights"]), ["vy·vy"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["active"]["index"], 4)
        with patch.object(lab, "library", side_effect=AssertionError):
            control, _ = lab.explore(lambda *s: lab.render(lab.old.turning(*s, .17)), 73)
        self.assertTrue(control["sufficient"])

    def test_third_degree_recovery_and_out_of_library_rejection(self):
        # 题目独立用闭式解生成，反弹按镜像折返。搜索端只拿到图像。
        def apparatus(f):
            def watch(pos, vel, push):
                u = vel + push
                t = torch.arange(1, FUTURE + 1)[None, :]
                x = pos[:, :1] + t * u[:, :1]
                y = pos[:, 1:] + t * u[:, 1:] + f(u[:, :1]) * t * (t + 1) / 2
                xy = torch.stack((x, y), -1)
                span = lab.SIZE - 2 * lab.RADIUS
                return lab.render(lab.RADIUS + span - ((xy - lab.RADIUS).remainder(2*span) - span).abs())
            return watch
        cubic, _ = lab.explore(apparatus(lambda x: .20 * x ** 3), 73)
        self.assertEqual([d["count"] for d in cubic["levels"]], [28, 153, 703])
        self.assertEqual(list(cubic["levels"][-1]["weights"]), ["vx·vx·vx"])
        self.assertTrue(cubic["passed"])
        switch, law = lab.explore(apparatus(lambda x: .19 * torch.sign(x)), 73)
        self.assertEqual(len(switch["levels"]), 3)
        self.assertFalse(switch["passed"])
        self.assertIsNone(law)


if __name__ == "__main__":
    unittest.main()
