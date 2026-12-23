"""第四十一课。恒速对照、跨时观测、三推预算及 AMD 批量推演。"""
from contextlib import closing
import os
import unittest

import torch

from lesson36_world import LIMIT
from lesson37 import interactive
from lesson40 import counterfactual, uniform
from lesson40_world import WORLDS, curves, exam, move
from lesson41 import play, refuted, verdict
from lesson41_plan import GPU, POLICIES, forecast
from lesson41_sense import infer, locate, measure
from physics import render


class Lesson41(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = interactive()

    def test_uniform_twin_moves_every_frame(self):
        _, wall = exam(64, 41101, 4)
        before = wall.clone()
        twin = uniform(wall)
        torch.testing.assert_close(wall, before)
        torch.testing.assert_close(twin[:, :3], wall[:, :3])
        # 只改速度、忘记移除停顿也会通过首帧检查，必须逐帧测两个端点。
        speed = twin[:, 3]
        self.assertTrue(((speed.abs() >= .062) & (speed.abs() <= .095)).all())
        self.assertTrue((speed*wall[:, 3] > 0).all())
        average = (curves(wall)[:, -1, 1]-wall[:, 1])/80
        torch.testing.assert_close(speed.abs(), average.abs().clamp(.062, .095))
        dy = curves(twin)[:, :, 1:].diff(dim=1)
        torch.testing.assert_close(dy, speed[:, None, None].expand_as(dy), atol=4e-6, rtol=0)

    def test_visual_tracking_after_delayed_push(self):
        p = torch.tensor([[3.28, 17.6], [27.15, 4.3]])
        v = torch.tensor([[-.91, .03], [.83, -.17]])
        action = torch.tensor([[.32, -.1], [-.15, -.45]])
        delay = torch.tensor([4, 8])
        wall = torch.tensor([[16.14, 10., 22., .1, 21., 48., 1.]]).repeat(2, 1)
        path, vel, bounced = move(p, v, wall, 0, 32, action, delay)
        camera = render(path)
        torch.testing.assert_close(locate(camera), path, atol=.0001, rtol=0)
        pos, speed, trace = measure(p, v, camera, action, delay)
        torch.testing.assert_close(pos, path[:, -1])
        torch.testing.assert_close(speed, vel)
        torch.testing.assert_close(trace[..., -1].bool(), bounced)
        state = infer(trace, True)
        self.assertEqual(state["located"].tolist(), [True, False])
        self.assertAlmostEqual(float(state["x"][0, 0]), 16.14, places=4)

    def test_joint_reuses_same_geometry_across_encounters(self):
        # y=10 不变。19.5 帧穿过，46.5 帧反弹。同一固定板无法同时解释。
        p = torch.tensor([[8., 10.]])
        v = torch.tensor([[-28.8/27, 0.]])
        wall = torch.tensor([[16., 10., 22., .25, 20., 60., 2.]])
        act, delay = torch.zeros_like(v), torch.zeros(1, dtype=torch.long)
        path = move(p, v, wall, 0, 48, act, delay)[0]
        trace = measure(p, v, render(path), act, delay)[2]
        self.assertFalse(infer(trace[:, :32], True)["located"].any())
        pooled, joint = infer(trace, False), infer(trace, True)
        self.assertEqual(int(joint["encounters"][0]), 2)
        self.assertEqual(int(joint["prob"].argmax(1)[0]), 3)
        self.assertLess(joint["prob"][0, 0], pooled["prob"][0, 0])
        self.assertGreater(joint["prob"][0, 3], pooled["prob"][0, 3])

    def test_frame_boundary_bounce_counted_once(self):
        p = torch.tensor([[5., 10.1]])
        v = torch.tensor([[1., 0.]])
        wall = torch.tensor([[16., 9., 21., 0., 81., 81., 0.]])
        act, delay = torch.zeros_like(v), torch.zeros(1, dtype=torch.long)
        path = move(p, v, wall, 0, 16, act, delay)[0]
        self.assertEqual(float(path[0, 10, 0]), 16.)
        trace = measure(p, v, render(path), act, delay)[2]
        self.assertEqual(int(infer(trace, True)["encounters"][0]), 1)

    def test_batch_padding_does_not_erase_last_evidence(self):
        p = torch.tensor([[5., 10.1], [3., 10.1]])
        v = torch.tensor([[1., 0.], [2.1, 0.]])
        wall = torch.tensor([[16.17, 9., 21., 0., 81., 81., 0.], [16.1, 9., 21., 0., 81., 81., 0.]])
        act, delay = torch.zeros_like(v), torch.zeros(2, dtype=torch.long)
        path = move(p, v, wall, 0, 32, act, delay)[0]
        trace = measure(p, v, render(path), act, delay)[2]
        for joint in (False, True):
            solo, batch = infer(trace[:1], joint), infer(trace, joint)
            self.assertEqual(batch["encounters"].tolist(), [1, 2])
            torch.testing.assert_close(batch["weights"][0], solo["weights"][0], atol=1e-8, rtol=1e-5)

    def test_same_past_same_decisions(self):
        # 板在第 48 帧后才开始移动。即使模拟器已持有真值，最后一次出手也不能使用它。
        opening, _ = exam(1, 41102, 4)
        op = tuple(t.repeat(2, 1) for t in opening)
        wall = torch.tensor([[16.12, 10., 22., 0., 81., 81., 0.], [16.12, 10., 22., .1, 0., 48., 1.]])
        r = play(self.models, op, wall, len(POLICIES)-1)
        torch.testing.assert_close(r["path"][0, :48], r["path"][1, :48])
        for s in r["steps"]:
            for key in ("action", "at", "gain", "challenge", "target", "rival"):
                torch.testing.assert_close(s[key][0], s[key][1])

    def test_early_goal_keeps_all_80_frames_and_three_push_limit(self):
        p = torch.tensor([[6., 16.]])
        op = p, torch.zeros_like(p), p
        wall = exam(1, 41103, 4)[1]
        # 无网络的直达策略在当前位置静置，前三帧已达标。
        for policy in range(len(POLICIES)):
            r = play((None, None, None), op, wall, policy)
            self.assertEqual(int(r["hitAt"][0]), 3)
            self.assertEqual(int(r["frames"][0]), 80)
            self.assertEqual(r["path"].shape, (1, 80, 2))
            self.assertEqual(len(r["reads"]), 3)
            self.assertEqual([s["decided"] for s in r["steps"]], [0, 16, 48])
            for s in r["steps"]:
                self.assertLessEqual(float(s["action"].norm()), LIMIT+1e-5)
                self.assertIn(int(s["at"][0])-s["decided"], (0, 4, 8, 12, 16))
                if bool(s["challenge"][0]):
                    self.assertEqual(s["decided"], 48)
                    self.assertNotEqual(int(s["target"][0]), int(s["rival"][0]))
            track, diff = counterfactual(op, wall, r)
            torch.testing.assert_close(track, r["path"])
            self.assertEqual(int(diff[0]), 0)

    def test_fixed_action_control_separates_after_early_goal(self):
        # 第 3 帧已进球。固定在第 48 帧向右推，停顿板会挡球，匀速板让球从上方穿过。
        p = torch.tensor([[14., 12.9]])
        v = torch.zeros_like(p)
        wall = torch.tensor([[16.1, 10., 22., .1, 20., 48., 1.]])
        push = torch.tensor([[1., 0.]])
        path = move(p, v, wall, 0, 80, push, torch.tensor([48]))[0]
        steps = [dict(action=act, decided=t, at=torch.tensor([t])) for t, act in ((0, v), (16, v), (48, push))]
        r = dict(path=path, steps=steps, frames=torch.tensor([80]))
        alt, first = counterfactual((p, v, p), uniform(wall), r)
        self.assertEqual(int(first[0]), 51)
        torch.testing.assert_close(alt[:, :50], path[:, :50])
        self.assertGreater(float(alt[0, 50, 0]), float(path[0, 50, 0]))

    def test_refutation_requires_prespecified_challenge_and_odds_drop(self):
        # 有挑战且明显反转、只换名次、未挑战、赔率大降但首选仍领先。
        prior = torch.tensor([[0., .2, 0., 0., .8]]).repeat(4, 1)
        prior[3, 1], prior[3, 4] = .01, .99
        after = torch.tensor([[0., .9, 0., 0., .1], [0., .51, 0., 0., .49],
                              [0., .9, 0., 0., .1], [0., .3, 0., 0., .7]])
        s = dict(target=torch.full((4,), 4), rival=torch.ones(4, dtype=torch.long),
                 challenge=torch.tensor([True, True, False, True]))
        r = dict(steps=[s], reads=[dict(prob=prior), dict(prob=after)])
        self.assertEqual(refuted(r).tolist(), [True, False, False, False])
        self.assertEqual(int(verdict(torch.full((1, 5), .2))[0]), -1)

    def test_forecast_keeps_bounce_after_goal(self):
        p, v = torch.tensor([[5., 16.]]), torch.tensor([[1., 0.]])
        walls = torch.tensor([[[16., 5., 25., 0., 81., 81., 0.]]])
        _, pattern, _ = forecast(p, v, torch.tensor([[7., 16.]]), walls, v[:, None]*0, 1, 16, None)
        self.assertEqual(float(pattern[0, 0, 0]), 2.)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu_forecast(self):
        rng = torch.Generator().manual_seed(41104)
        actions = (torch.rand(8, 16, 2, generator=rng)*1.8-.9).repeat(1, 5, 1)
        op, wall = exam(8, 41104, 4)
        walls = torch.stack([exam(8, 41104, w)[1] for w in range(len(WORLDS))]+[uniform(wall)], 1)
        with closing(GPU()) as gpu:
            for start in (16, 48):
                expected = forecast(*op, walls, actions, 16, start, None)
                actual = forecast(*op, walls, actions, 16, start, gpu)
                torch.testing.assert_close(actual[0], expected[0], atol=.0001, rtol=.0001)
                torch.testing.assert_close(actual[1:], expected[1:])
                self.assertEqual(actual[2].tolist(), [4*i for i in range(5) for _ in range(16)])
            small = tuple(t[:2] for t in op)
            cpu = play(self.models, small, wall[:2], len(POLICIES)-1)
            result = play(self.models, small, wall[:2], len(POLICIES)-1, gpu)
            for key in ("path", "hitAt", "kind"):
                torch.testing.assert_close(cpu[key], result[key])


if __name__ == "__main__":
    unittest.main()
