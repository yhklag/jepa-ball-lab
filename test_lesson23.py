"""第二十三课。检查因果时间线、随机分支、请求隔离和实录复算。"""
import json
import os
import unittest

import torch

import lesson23 as lab
import lesson23_train as train
from lesson16_world import advance
from lesson20_train import precise_gpu
from lesson21_world import LAST
from lesson23_world import AGES, CALIBRATION, PAIRS, STATES, openings, physical, records


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.opening = openings(4, 239993)
        cls.rows, cls.actions = torch.arange(4), torch.tensor([0, 7, 11, 23])
        cls.saved = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)
        cls.demo = json.loads((lab.RUNS / "lesson23.json").read_text("utf8"))

    def test_commands_expose_one_field_only(self):
        self.assertEqual(len({train.FIT_SEED, train.READ_SEED, train.TEST_SEED}), 3)
        self.assertEqual(len(set(PAIRS)), 12)
        for i, (a, b) in enumerate(PAIRS):
            (e, t), (f, u) = STATES[a], STATES[b]
            self.assertEqual((e != f, t != u), (i >= 6, i < 6))
            q = lab.QUERIES[lab.request(a, b)]
            self.assertEqual(q.sum(), 1)
            self.assertEqual(q.argmax(), u if i < 6 else f + 3)
        for a, b in [(1, 1), (1, 5)]:
            with self.assertRaises(ValueError):
                lab.request(a, b)

    def test_command_history_and_first_visible_frame(self):
        film, speed, issued, _ = self.opening
        lags = torch.tensor(CALIBRATION) - issued
        self.assertTrue((lags[:, 0] == 0).all())
        self.assertTrue((lags[:, 1] == 5).all())
        self.assertTrue(((lags[:, 2] == 3) | (lags[:, 2] == 5)).all())
        for i, (env, age) in enumerate(STATES):
            cmd = records(self.opening, i, self.rows, self.actions)
            self.assertTrue((cmd.any(-1).sum(-1) == 5).all())
            # 从视频开始按发令与延迟逐步重建，包括末推，核对与分段模拟相同。
            for branch, lag in enumerate(((0, 0), (5, 5), (3, 5))[env]):
                actions = torch.zeros(len(film), LAST + 6, 2)
                actions[:, CALIBRATION] = cmd[self.rows[:, None], issued[:, env]]
                due = LAST - AGES[age] + lag
                self.assertGreaterEqual(due, LAST)
                actions[:, due] = cmd[:, LAST - AGES[age]]
                x, v = film[:, 1], film[:, 1] - film[:, 0]
                future = physical(self.opening, i, self.rows, self.actions)
                for t in range(1, LAST + 6):
                    x, v, _ = advance(x, v + actions[:, t], torch.zeros(4), torch.full((4,), .12))
                    expected = film[:, t + 1] if t < LAST else future[:, branch, t - LAST]
                    torch.testing.assert_close(x, expected, atol=4e-5, rtol=1e-5)
                    if t == LAST - 1:
                        torch.testing.assert_close(v, speed, atol=1e-5, rtol=1e-5)

    def test_stochastic_scoring_never_selects_a_lucky_branch(self):
        truth = torch.zeros(1, 2, 6, 2)
        truth[:, 1, :, 0] = 4
        paths = torch.stack([truth[:, 0], truth.mean(1)])
        target = torch.zeros(1, 4, dtype=torch.long)
        scores = train.evaluate(target.expand(2, -1, -1), paths, target, truth)
        self.assertEqual([s["ade"] for s in scores], [2., 2.])
        self.assertEqual([s["mid"] for s in scores], [2., 0.])
        self.assertEqual(scores[1]["joint"], 0.)

    def test_same_future_can_have_different_causes(self):
        immediate = physical(self.opening, 0, self.rows, self.actions)
        due = physical(self.opening, 3, self.rows, self.actions)
        torch.testing.assert_close(immediate, due, rtol=0., atol=0.)
        self.assertFalse(torch.equal(records(self.opening, 0, self.rows, self.actions),
                                     records(self.opening, 3, self.rows, self.actions)))
        for result in [self.demo, *self.demo["repeats"]]:
            # 两题的目标重放不会全被同分时的编号顺序排除。
            for task in (0, 7):
                self.assertGreater(result["scores"][task][-1]["match"], 0.)

    @torch.no_grad()
    def test_same_evidence_cannot_distinguish_worlds(self):
        opening = openings(train.TEST, train.TEST_SEED)
        rows = (opening[2][:, 1] == opening[2][:, 2]).all(-1).nonzero().flatten()
        self.assertEqual(len(rows), self.demo["identical"])
        self.assertGreater(len(rows), 0)
        acts = torch.zeros_like(rows)
        for a, b in [(1, 4), (2, 5)]:
            torch.testing.assert_close(records(opening, a, rows, acts), records(opening, b, rows, acts))
            fixed, random = (physical(opening, s, rows, acts) for s in (a, b))
            torch.testing.assert_close(fixed[:, 0], random[:, 1])
            self.assertTrue(((fixed[:, 0] - random[:, 0]).abs().sum((1, 2)) > 0).all())
        for model in range(6):
            total = sum(s[model]["env"] for s in self.demo["ambiguous"])
            self.assertLessEqual(total, 1.00001)

    @torch.no_grad()
    def test_frozen_prediction_and_isolation(self):
        net, enc = lab.frozen_gru(), lab.frozen_encoder()[0]
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        models, probe = lab.restore(self.saved, "cpu")
        h, motion = lab.bank(net, enc, self.opening, self.rows, self.actions, "cpu")
        z, pos = lab.camera(enc, self.opening[0])
        for src, dst in PAIRS:
            states = lab.conditions(models, h, src, dst)
            poisoned = h.clone()
            poisoned[dst] = float("nan")
            torch.testing.assert_close(states[:-1], lab.conditions(models, poisoned, src, dst)[:-1])
            _, paths = lab.predict(net, enc, probe, states, motion)
            for k, code in [(0, src), (-1, dst)]:
                x = lab.tokens(z, pos, records(self.opening, code, self.rows, self.actions))
                first = pos[:, -1] + net(x)[1][:, -1]
                torch.testing.assert_close(first, paths[k, :, 0])
            self.assertTrue(paths.isfinite().all())

    def test_replay(self):
        data = lab.run_experiment(self.demo["seed"])
        for current, saved in zip(data["examples"], self.demo["examples"], strict=True):
            for key in ("source", "target", "history", "altHistory", "start", "factual", "counter"):
                self.assertEqual(current[key], saved[key])
            for a, b in zip(current["states"], saved["states"], strict=True):
                self.assertEqual(a["read"], b["read"])
                torch.testing.assert_close(torch.tensor(a["path"]), torch.tensor(b["path"]),
                                           atol=2e-5, rtol=1e-6)
        self.assertEqual(len(data["examples"]), 12)
        self.assertEqual(data["seeds"], list(train.SEEDS))

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_context(self):
        with precise_gpu():
            enc, net = lab.frozen_encoder()[0].cuda(), lab.frozen_gru().cuda()
            models, probe = lab.restore(self.saved, "cuda")
            result = train.exam(net, enc, models, probe)
            for actual, expected in zip(result["scores"], self.demo["scores"], strict=True):
                for a, b in zip(actual, expected, strict=True):
                    for key, value in a.items():
                        self.assertAlmostEqual(value, b[key], delta=.002)
            for a, b in zip(result["order"], self.demo["order"], strict=True):
                self.assertAlmostEqual(a["gap"], b["gap"], delta=.002)
                self.assertAlmostEqual(a["both"], b["both"], delta=.002)


if __name__ == "__main__":
    unittest.main()
