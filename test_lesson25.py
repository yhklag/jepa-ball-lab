"""第二十五课。无泄漏的时序、候选准入和实录复算。"""
import json
import os
import unittest
from types import SimpleNamespace

import torch

import lesson25 as lab
import lesson25_train as train
from lesson25_world import ROUNDS, STEPS, schedule, simulate


class Lesson25Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.demo = json.loads((lab.RUNS / "lesson25.json").read_text("utf8"))
        cls.weights = torch.load(lab.WEIGHTS, weights_only=True, map_location="cpu")

    def test_schedule(self):
        p, lag, _, _, first, second = schedule(64, 1070)
        torch.testing.assert_close(p.sum(-1), torch.ones_like(lag, dtype=torch.float))
        self.assertTrue((p.gather(-1, lag[..., None]) > 0).all())
        self.assertGreater(len(first.unique()), 1)
        self.assertTrue((first > lab.WARMUP).all())
        self.assertTrue((p[0, :, :, 3] == .5).all())
        self.assertTrue((p[1, :, :, 3].diff() >= 0).all())
        t = torch.arange(1, ROUNDS + 1)
        self.assertTrue(torch.equal(p[2, :, :, 3] == .5, t >= first[:, None]))
        for d, onset in ((7, first), (9, second)):
            self.assertTrue(torch.equal(p[3, :, :, d] > 0, t >= onset[:, None]))
        self.assertEqual(tuple(lab.LAGS), (0, 3, 5))

    def test_unseen_time_without_prebuilt_path(self):
        model = lab.predictor()
        model.load_state_dict(self.weights)
        bank = lab.Branches(model, torch.zeros(1, 24, lab.WIDTH + 6), torch.ones(1, 2))
        self.assertEqual(bank.built, set(lab.LAGS))
        self.assertFalse(bank.paths[:, [7, 8, 9]].any())
        self.assertEqual(tuple(bank.paths.shape), (1, STEPS, 24, STEPS, 2))
        bank.add(8)
        torch.testing.assert_close(bank.paths[:, 8, 1, :8], bank.free[:, :8])
        self.assertNotIn(9, bank.built)

    def test_independent_repeat_on_new_direction(self):
        # 用准确模板单测准入规则。故意使用正式题目中没有的 8 帧。
        start = torch.full((1, 2), 16.)
        velocity = torch.zeros_like(start)
        pushes = train.pushes(*lab.ACTIONS.T)
        paths = simulate(start, velocity, pushes[None], torch.arange(STEPS)[:, None])
        free = simulate(start, velocity, velocity, torch.tensor([0]))
        bank = SimpleNamespace(paths=paths[None], free=free, add=lambda _: None)
        ctrl = lab.Tracker(bank, torch.tensor([5, 5, 3]), torch.zeros(3, dtype=torch.long))
        action = torch.full((3,), 1)
        for t in range(lab.WARMUP):
            ctrl.observe(action, paths[3 if t % 2 else 5, action])
        observation = paths[torch.tensor([8, 3, 8]), action]
        _, proposed, confirmed = ctrl.observe(action, observation)
        self.assertEqual(proposed.tolist(), [8, -1, -1])
        self.assertTrue((confirmed == -1).all())
        _, _, confirmed = ctrl.observe(action, observation)
        self.assertTrue((confirmed == -1).all())
        prior, new_action, active, mean = ctrl.plan(action)
        self.assertTrue(active[0])
        self.assertNotEqual(int(new_action[0] // 3), 0)
        torch.testing.assert_close(mean, (paths[:, new_action].transpose(0, 1) * prior[..., None, None]).sum(1))
        _, _, confirmed = ctrl.observe(new_action, paths[torch.tensor([8, 3, 8]), new_action])
        self.assertEqual(confirmed.tolist(), [8, -1, -1])
        self.assertTrue((prior[:, 8] == 0).all())
        self.assertEqual((ctrl.plan(action)[0][:, 8] > 0).tolist(), [True, False, False])
        self.assertEqual(lab.deviation(paths[11, 1:2], free).item(), -1)

    def test_demo_is_predict_then_update(self):
        data = lab.run_experiment(self.demo["seed"])
        for example, saved in zip(data["examples"], self.demo["examples"], strict=True):
            for run, ref in zip(example["runs"], saved["runs"], strict=True):
                for t, (row, wanted) in enumerate(zip(run, ref, strict=True)):
                    for k in ("alarm", "active", "lag", "guess", "proposal", "confirm", "known", "action"):
                        self.assertEqual(row[k], wanted[k])
                    if row["guess"] is not None:
                        self.assertAlmostEqual(row["fit"], wanted["fit"], delta=.00005)
                    if row["proposal"] is not None or row["confirm"] is not None:
                        self.assertGreater(row["best"], .75)
                        self.assertLess(row["fit"], min(.62, .68 * row["best"]))
                    self.assertAlmostEqual(sum(row["prior"]), 1., delta=.00004)
                    if t:
                        self.assertEqual(row["prior"], run[t - 1]["post"])
                    if row["confirm"] is not None:
                        d = row["confirm"]
                        self.assertEqual(row["prior"][d], 0.)
                        self.assertGreater(row["post"][d], 0.)
                    score = sum((a - b) ** 2 for a, b in zip(row["truth"], row["prior"]))
                    self.assertAlmostEqual(row["loss"], score, delta=.00005)
                for k in ("prior", "post", "seen", "pred", "actual"):
                    torch.testing.assert_close(torch.tensor([o[k] for o in run]),
                                               torch.tensor([o[k] for o in ref]), atol=3e-5, rtol=1e-5)

    def test_false_discovery_and_censoring(self):
        # 有提前误报、过早增加、从未报警的局。发现用时只在命中的局上计算。
        shape = (4, 6, 2, ROUNDS)
        flag = torch.zeros(shape, dtype=torch.bool)
        confirm = torch.full(shape, -1)
        flag[3, 5, 0, [19, 31]] = True
        confirm[3, 5, 0, [44, 75]] = torch.tensor([7, 9])
        confirm[3, 5, 1, 39] = 9
        data = dict(alarm=flag, active=flag, confirm=confirm, proposal=confirm, action=flag.long(),
                    loss=flag.float(), trajectory=flag.float())
        row = train.scores(data, torch.tensor([30, 30]), torch.tensor([70, 70]))[3][5]
        self.assertEqual(row["preAlarm"], .5)
        self.assertEqual(row["alarm"], .5)
        self.assertEqual(row["delay"], 3.)
        self.assertEqual(row["both"], .5)
        self.assertEqual(row["falseNew"], .5)
        self.assertEqual(row["lag9Delay"], 7.)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with train.precise_gpu():
            model = lab.predictor().cuda().eval()
            model.load_state_dict(self.weights)
            result, tape, _ = lab.stream(lab.frozen_encoder()[0].cuda(), lab.frozen_gru().cuda(),
                                         model, train.TEST, train.TEST_SEED, "cuda")
            scores = train.scores({k: v.cpu() for k, v in result.items() if k != "prior"},
                                  tape[-2].cpu(), tape[-1].cpu())
        for group, ref in zip(scores, self.demo["runs"][0], strict=True):
            for actual, wanted in zip(group, ref, strict=True):
                for k in ("loss", "trajectory", "alarm", "both", "falseNew", "meanForce"):
                    self.assertAlmostEqual(actual[k], wanted[k], delta=.002)


if __name__ == "__main__":
    unittest.main()
