"""第二十四课。核对概率、独立抽签、决策隔离、停止规则和 GPU 回执。"""
import json
import os
import unittest

import torch

import lesson24 as lab
import lesson24_train as train
from lesson20_train import precise_gpu
from lesson24_world import BUDGET, EDGE, LAGS, SIGMA, draw
from lesson3 import generator


class ProbabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.rates = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., .5, .5]])
        cls.demo = json.loads((lab.RUNS / "lesson24.json").read_text("utf8"))
        cls.saved = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)

    def test_physics_and_hidden_environment(self):
        world = lab.openings(4, 248001)
        paths = lab.futures(world)
        self.assertEqual(paths.shape, (4, 24, 3, 6, 2))
        # 延迟3帧与5帧的前三步相同。只有第35帧才出现区别。
        torch.testing.assert_close(paths[:, :, 1, :3], paths[:, :, 2, :3])
        for a, step in [(0, 0), (1, lab.SENSOR)]:
            self.assertTrue(((paths[:, :, a, step] - paths[:, :, 2, step]).norm(dim=-1) > 0).all())
        env = torch.arange(3)
        lag = draw(env, 10000, generator(248002))
        self.assertTrue((lag[0] == 0).all() and (lag[1] == 2).all())
        for k in (1, 2):
            after = lag[2, 1:][lag[2, :-1] == k]
            self.assertAlmostEqual((after == 1).float().mean().item(), .5, delta=.03)

    def test_entropy_decomposition(self):
        p = torch.eye(3)
        torch.testing.assert_close(lab.uncertainty(p, self.rates), torch.tensor([[0., 0.], [0., 0.], [0., 1.]]))
        prior = torch.full((1, 3), 1 / 3)
        parts = lab.uncertainty(prior, self.rates)
        torch.testing.assert_close(prior @ self.rates, torch.tensor([[1 / 3, 1 / 6, 1 / 2]]))
        torch.testing.assert_close(parts.sum(-1), lab.entropy(prior @ self.rates))
        self.assertAlmostEqual(parts[0, 1].item(), 1 / 3, places=6)

    def test_sensor_and_information(self):
        origin = torch.tensor([0., 0.])
        cells = torch.cartesian_prod(torch.tensor([-2., 0., 2.]), torch.tensor([-2., 0., 2.]))
        torch.testing.assert_close(lab.observe(cells.flip(1), origin), torch.arange(9))
        delta = torch.tensor([[[[EDGE, 0.], [0., -EDGE], [0., 0.]]]])
        sensor = lab.likelihood(delta, self.rates)
        torch.testing.assert_close(sensor.sum(-1), torch.ones(1, 1, 3))
        noise = SIGMA * torch.randn(40000, 2, generator=generator(248003))
        bins = lab.observe(delta[0, 0, 0], noise).bincount(minlength=9).float() / len(noise)
        torch.testing.assert_close(sensor[0, 0, 0], bins, atol=.012, rtol=0.)
        p = torch.full((1, 3), 1 / 3)
        gain = lab.gains(p, sensor)
        self.assertGreater(gain.item(), .1)
        identical = sensor[:, :, :1].expand(-1, -1, 3, -1)
        self.assertAlmostEqual(lab.gains(p, identical).item(), 0., places=5)
        self.assertAlmostEqual(lab.gains(torch.tensor([[0., 0., 1.]]), sensor).item(), 0., places=5)
        # 和逐格枚举后验熵的定义独立比较。
        evidence = sensor[0, 0].T
        posterior = lab.update(p, evidence)
        expected = (lab.entropy(posterior) * (p * evidence).sum(-1)).sum()
        torch.testing.assert_close(gain[0], lab.entropy(p) - expected)

    def test_energy_rewards_probabilities(self):
        # 两种等概率未来相隔4像素。均值与最高概率单支的期望距离都是2。
        paths = torch.zeros(1, 1, 3, 6, 2)
        paths[:, :, 2, :, 0] = 4
        p = self.rates[2:]
        best, mean, multi = train.energy(paths, paths, p, p)
        self.assertAlmostEqual(best.item(), 2., places=5)
        self.assertAlmostEqual(mean.item(), 2., places=5)
        self.assertAlmostEqual(multi.item(), 1., places=5)
        self.assertGreater(train.energy(paths, paths, self.rates[:1], p)[2].item(), multi.item())

    def test_action_cannot_see_truth_or_future_noise(self):
        n = 2
        world = lab.openings(n, 248004)
        paths = lab.futures(world)
        start = world[0][:, -1]
        draws = lab.trials(n, 248004, "cpu")
        expected = lab.explore(paths, start, self.rates, paths, draws, 3, trace=True)
        env, lag, noise, choices = draws
        changed = noise.clone()
        changed[:, 1:] += 100
        other = lab.explore(paths, start, self.rates, paths, (env.flip(0), lag, changed, choices), 3, trace=True)
        torch.testing.assert_close(expected[2][:2], other[2][:2])
        torch.testing.assert_close(expected[3][1][0], other[3][1][0])
        first = expected[3][0][0].view(3, n)
        torch.testing.assert_close(first, first[:1].expand_as(first))
        for action, gain, _, _ in expected[3]:
            torch.testing.assert_close(action, gain.argmax(-1))
        for i, length in enumerate(expected[0]):
            tail = expected[2][int(length):, i]
            torch.testing.assert_close(tail, tail[0].expand_as(tail))

    def test_ideal_five_late_observations(self):
        world = lab.openings(1, 248005)
        paths = lab.futures(world)
        draws = lab.trials(1, 248005, "cpu")
        draws[1][2, :] = 2
        count, guess, history, _ = lab.explore(paths, world[0][:, -1], self.rates, paths, draws, 4)
        self.assertEqual(count.tolist(), [1, 5, 5])
        self.assertEqual(guess.tolist(), [0, 1, 1])
        self.assertAlmostEqual(history[5, 2, 1].item(), 32 / 33, places=5)
        draws[1][2, 3] = 1
        count, guess, _, _ = lab.explore(paths, world[0][:, -1], self.rates, paths, draws, 4)
        self.assertEqual(int(count[2]), 4)
        self.assertEqual(int(guess[2]), 2)

    def test_replay_and_budget(self):
        self.assertNotEqual(train.TEST_SEED, train.FIT_SEED)
        self.assertEqual(list(train.SEEDS), self.demo["seeds"])
        self.assertEqual(list(LAGS), self.demo["lags"])
        data = lab.run_experiment(self.demo["seed"])
        for a, b in zip(data["examples"], self.demo["examples"], strict=True):
            for run, ref in zip(a, b, strict=True):
                self.assertEqual(run["decision"], ref["decision"])
                for step, stored in zip(run["steps"], ref["steps"], strict=True):
                    for k in ("action", "lag", "obs"):
                        self.assertEqual(step[k], stored[k])
                    for k in ("prior", "post", "prob", "paths", "mean", "actual", "before", "after"):
                        torch.testing.assert_close(torch.tensor(step[k]), torch.tensor(stored[k]), atol=2e-5, rtol=1e-5)
        for run in self.demo["runs"]:
            for score in run["scores"]:
                self.assertAlmostEqual(sum(score[k] for k in ("correct", "open", "wrong")), 1., places=5)
                self.assertTrue(1 <= score["count"] <= BUDGET)
                self.assertEqual(score["correct"], score["curve"][-1])
            for k in ("count", "correct", "wrong", "open"):
                self.assertEqual(run["scores"][3][k], run["thresholds"][1][k])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_probabilities(self):
        with precise_gpu():
            enc, net = lab.frozen_encoder()[0].cuda(), lab.frozen_gru().cuda()
            model = lab.predictor().cuda().eval()
            model.load_state_dict(self.saved["model"])
            data = train.dataset(enc, net, train.TEST, train.TEST_SEED, "cuda")
            draws = lab.trials(train.TEST, train.TEST_SEED, "cuda")
            result = train.exam(model, self.saved["rates"].cuda(), data, draws)
            for name, keys in [("scores", ("count", "correct", "wrong", "open")),
                               ("forecast", ("map", "mean", "multi", "brier", "know", "noise", "ece"))]:
                for a, b in zip(result[name], self.demo["runs"][0][name], strict=True):
                    for k in keys:
                        self.assertAlmostEqual(a[k], b[k], delta=.002)


if __name__ == "__main__":
    unittest.main()
