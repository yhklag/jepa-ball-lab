"""第十五课的同条件发球、隐藏状态与作用规律。"""

import math
import unittest

import torch

import lesson15 as lab
from lesson15_world import fly
from physics import FUTURE, render, rollout


class LessonFifteenTests(unittest.TestCase):
    def test_same_launch_opposite_spins(self):
        pos = torch.full((2, 2), 16.)
        speed = torch.tensor([[.4, 0.]]).repeat(2, 1)
        push = torch.tensor([[.6, 0.]]).repeat(2, 1)
        past = render(lab.history(pos, speed))
        self.assertTrue(torch.equal(past[0], past[1]))
        xy = fly(pos, speed, push, torch.tensor([1., -1.]))
        # 冲量仅施加一次，正反自旋产生镜像轨迹，保留相同速率。
        phase = math.radians(8) * torch.arange(1, FUTURE + 1)
        offset = torch.stack((phase.cos(), phase.sin()), -1).cumsum(0)
        torch.testing.assert_close(xy[0], 16 + offset)
        torch.testing.assert_close(xy[1], 16 + offset * torch.tensor([1., -1.]))

    def test_zero_spin_and_corner_bounce(self):
        pos = torch.tensor([[29.9, 1.8]])
        speed = torch.tensor([[.8, -.2]])
        push = torch.tensor([[.4, -.3]])
        xy = fly(pos, speed, push, torch.zeros(1))
        torch.testing.assert_close(xy[0, 0], torch.tensor([29.7, 1.9]))
        torch.testing.assert_close(xy, rollout(pos, speed + push, FUTURE + 1)[:, 1:])

    def test_panel_resets_each_ball_without_markers(self):
        spins = torch.tensor([.75, -.5, .75])
        images, push = lab.panel(spins)
        self.assertTrue(torch.equal(images[0], images[2]))
        for i, spin in enumerate(spins):
            xy = fly(torch.full_like(push, 16), torch.zeros_like(push), push, spin, lab.FRAMES)
            self.assertTrue(torch.equal(images[i], render(xy)))

    def test_missing_code_cannot_distinguish_twins(self):
        net = lab.network()
        z = torch.ones(2, lab.CONTEXT, lab.DIM)
        h = torch.tensor([-.8, .7])
        pred = lab.predict(net, z, torch.ones(2, 2), h, torch.zeros(2))
        swapped = lab.predict(net, z, torch.ones(2, 2), h.flip(0), torch.zeros(2))
        self.assertTrue(torch.equal(pred, swapped))
        torch.testing.assert_close(pred[0], pred[1])

    def test_discovery_depends_on_variation(self):
        a = torch.tensor([-1., 1., -1., 1.])
        b = torch.tensor([-1., -1., 1., 1.])
        self.assertEqual(lab.discover(torch.ones(4, 2))[0], 0)
        rank, share, center, axis = lab.discover(torch.stack((a, 2*a), 1) + 5)
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(share, 1.)
        torch.testing.assert_close(center, torch.full((2,), 5.))
        self.assertIsNotNone(axis)
        self.assertEqual(lab.discover(torch.stack((a, b), 1))[0], 2)

    def test_learn_constant_force_instead_of_rotation(self):
        # 由独立闭式解生成视频，隐藏量改变恒力。用未见过的隐码与速度验证。
        h = torch.linspace(-1., 1., 17)
        force = torch.tensor([.12, -.08])
        push = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        t = torch.arange(1, lab.FRAMES + 1)[:, None]
        xy = 16 + push[:, None] * t + h[:, None, None, None] * force * t * (t + 1) / 2
        law = lab.fit_law(render(xy), push, h)
        torch.testing.assert_close(law[1, 2], force, atol=.005, rtol=0)
        vel = torch.tensor([[.3, -.5]])
        coeff = lab.matrix(law, torch.tensor([.7]))
        path = lab.simulate(torch.full_like(vel, 16), vel, torch.zeros_like(vel), coeff, lab.FRAMES)
        expected = 16 + vel * t + .7 * force * t * (t + 1) / 2
        torch.testing.assert_close(path[0], expected, atol=.04, rtol=0)

    def test_probe_order_and_prefix_isolation(self):
        pos = torch.full((2, 2), 16.)
        speed = torch.tensor([[.31, 0.]]).repeat(2, 1)
        past = render(lab.history(pos, speed))
        hidden = torch.tensor([-.75, .55])
        calls = []

        def watch(action):
            calls.append(action)
            return render(fly(pos, speed, action, hidden, lab.FRAMES))

        trials, gaps = lab.probe(past, watch, lab.generator(153), paired=True)
        self.assertEqual(len(calls), 4)
        self.assertTrue(torch.equal(calls[0], lab.ACTIONS_T[gaps.argmax(1)]))
        self.assertTrue(torch.equal(calls[1], torch.zeros_like(speed)))
        self.assertTrue(torch.equal(calls[2][0], calls[2][1]))
        torch.testing.assert_close(calls[3].norm(dim=1), calls[0].norm(dim=1))
        torch.testing.assert_close(torch.nn.functional.normalize(calls[3]),
                                   torch.nn.functional.normalize(calls[2]))
        trial = trials["active"]
        for t in range(1, lab.FRAMES):
            prefix = lab.infer(past, calls[0], trial["observed"][:, :t], lab.learned()[1])
            torch.testing.assert_close(prefix, trial["code"][:, :t])

    def test_frozen_model_transfers_to_new_launch(self):
        r = lab.run_experiment(73)
        self.assertTrue(r["pair"]["identical"])
        self.assertLess(r["pair"]["forecastGap"], 1e-5)
        self.assertGreater(r["pair"]["separation"], 10)
        self.assertTrue(r["exam"]["passed"])
        scores = r["exam"]["scores"]
        self.assertLess(scores["active"]["mae"][-1], scores["passive"]["mae"][-1])
        self.assertLess(scores["active"]["end"], scores["shuffled"]["end"])
        self.assertGreater(r["exam"]["reset"]["active"], r["exam"]["reset"]["none"])
        self.assertAlmostEqual(r["refAngles"][1], 8., delta=.25)


if __name__ == "__main__":
    unittest.main()
