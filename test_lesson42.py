"""第四十二课。共用动作、证据门槛、停止探索以及三通道 GPU 推演。"""
from contextlib import closing
import os
import unittest

import torch

from lesson36_world import LIMIT, judge
from lesson37 import interactive
from lesson40 import counterfactual, uniform
from lesson40_world import WORLDS, exam, move
from lesson41_sense import infer, measure
from lesson42 import answer, describe, play
from lesson42_plan import GPU, bounds, forecast, plan
from lesson42_search import search
from physics import render


class Lesson42(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = interactive()

    def test_shared_actions_budget_and_replay(self):
        op, wall = exam(1, 42205, 4)
        baseline, search_only, probe, stop, first_only = [play(self.models, op, wall, i) for i in range(5)]
        for a, b, n in ((baseline, search_only, 80), (probe, stop, 48), (probe, first_only, 16)):
            torch.testing.assert_close(a["path"][:, :n], b["path"][:, :n])
            for x, y in zip(a["steps"], b["steps"], strict=True):
                if x["decided"] < n:
                    torch.testing.assert_close(x["action"], y["action"])
                    torch.testing.assert_close(x["at"], y["at"])
        for r in (baseline, search_only, probe, stop, first_only):
            self.assertEqual([s["decided"] for s in r["steps"]], [0, 16, 48])
            for s in r["steps"]:
                self.assertIn(int(s["at"][0])-s["decided"], (0, 4, 8, 12, 16))
                self.assertLessEqual(float(s["action"].norm()), LIMIT+1e-5)
                if r is not stop or s["decided"] < 48:
                    self.assertFalse(s["stop"].any())
            self.assertEqual(r["path"].shape, (1, 80, 2))
            self.assertEqual(int(r["frames"][0]), 80)
            hit, at = judge(r["path"], op[2])
            torch.testing.assert_close(r["hitAt"], hit.long()*at)
            replay, diff = counterfactual(op, wall, r)
            torch.testing.assert_close(replay, r["path"])
            self.assertEqual(int(diff[0]), 0)
        # 匀速替代只换挡板，独立逐帧执行原动作和施力时刻。
        alt = uniform(wall)
        path, first = counterfactual(op, alt, stop)
        p, v = op[:2]
        for t in range(80):
            action = sum((s["action"] for s in stop["steps"] if int(s["at"][0]) == t), torch.zeros_like(v))
            segment, v, _ = move(p, v, alt, t, 1, action, torch.tensor([0]))
            p = segment[:, 0]
            torch.testing.assert_close(p, path[:, t])
        changed = (path-stop["path"]).abs().amax(-1)[0] > 1e-5
        self.assertEqual(int(first[0]), int(changed.int().argmax())+1 if changed.any() else 0)

    def test_insufficient_evidence(self):
        # 同样的温和偏好，能找到匀速反例、尚未定位、已排除匀速是三种不同情况。
        prob = torch.tensor([[.1, .1, .1, .1, .6]]).repeat(4, 1)
        prob[-1] = .2
        state = dict(prob=prob, located=torch.tensor([True, False, True, True]),
                     exists=torch.tensor([True, False, False, False]))
        self.assertEqual(answer(state, 0).tolist(), [4, 4, 4, -1])
        for policy in (1, 2, 3):
            self.assertEqual(answer(state, policy).tolist(), [-1, -1, 4, -1])

    @torch.no_grad()
    def test_stop_after_goal_or_aim_for_goal(self):
        # 相同的高权重和现场，仅切换是否进球。进球后可直接滑行，未进球仍须瞄准。
        p, v = torch.tensor([[5., 12.]]).repeat(2, 1), torch.zeros(2, 2)
        trace = torch.zeros(2, 48, 6)
        trace[:, :, :2] = p[:, None]
        trace[:, :, 4] = p[:, :1]
        state = infer(trace, True)
        state.update(search(trace, state))
        state["prob"] = torch.tensor([[.99, .005, .005, 0., 0.]]).repeat(2, 1)
        images, target = render(p[:, None].repeat(1, 4, 1)), render(p+torch.tensor([6., 0.]))
        s = plan(self.models, images, target, p, v, state, trace, 3, 48, torch.tensor([True, False]), None)
        self.assertEqual(s["stop"].tolist(), [True, True])
        self.assertEqual(float(s["action"][0].norm()), 0.)
        self.assertGreater(float(s["action"][1].norm()), 0.)

    def test_early_goal_does_not_truncate_evidence(self):
        p = torch.tensor([[15., 10.]])
        op = p, torch.zeros_like(p), p
        wall = exam(1, 42207, 4)[1]
        r = play(self.models, op, wall, 3)
        entry = describe(r, op, uniform(wall), 3)
        self.assertEqual(entry["hitAt"], 3)
        self.assertEqual(len(entry["path"]), 80)
        self.assertEqual(len(entry["alternate"]), 80)
        self.assertEqual([read["at"] for read in entry["reads"]], [0, 16, 48, 80])
        for i, read in enumerate(entry["reads"][1:]):
            state = r["reads"][i]
            self.assertEqual(read["intervals"], state["intervals"][0])
            self.assertEqual(read["example"] is not None, bool(state["exists"][0]))
            if read["example"] is not None:
                curve = torch.tensor(read["exampleWall"])
                speed = torch.full_like(curve[1:, 1:], read["example"])
                torch.testing.assert_close(curve[:, 1:].diff(dim=0), speed, atol=.000005, rtol=0)
        self.assertEqual(entry["reads"][-1]["kind"], entry["kind"])

    def test_frame_end_not_counted_twice_in_bounds(self):
        p, v = torch.tensor([[5., 10.1]]), torch.tensor([[1., 0.]])
        wall = torch.tensor([[16., 10., 22., -.075, 81., 81., 0.]])
        action, delay = torch.zeros_like(v), torch.tensor([0])
        path = move(p, v, wall, 0, 16, action, delay)[0]
        trace = measure(p, v, render(path), action, delay)[2]
        left, right, _, _ = bounds(trace, wall[:, None])[0, 0]
        self.assertTrue(left <= -.075 <= right)

    def test_reject_requires_both_history_and_new_passage(self):
        # t=20.5 在 y=11.7 穿过，匀速板只剩 v>1.7/20.5。
        # t=50 在 y=13.55 若反弹则 v<=3.55/50，两个条件单独可行、合起来矛盾。
        trace = torch.zeros(1, 48, 6)
        trace[0, 20] = torch.tensor([15.5, 11.7, 1., 0., 16.5, 0.])
        walls = torch.tensor([[[16., 10., 22., .10, 22., 48., 1.],
                               [16., 10., 22., .09, 81., 81., 0.]]])
        p, v = torch.tensor([[15., 13.55]]), torch.tensor([[.5, 0.]])
        actions = torch.zeros(1, 1, 2)
        for history, expected in ((trace*0, [0., 0.]), (trace, [1., 0.])):
            initial = bounds(history, walls)
            scores = forecast(p, v, p, walls, initial, actions, 1, 48, None)
            self.assertEqual(scores[0, 0, :, 1].tolist(), [1., 0.])
            self.assertEqual(scores[0, 0, :, 2].tolist(), expected)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu_forecast(self):
        rng = torch.Generator().manual_seed(42206)
        actions = (torch.rand(8, 16, 2, generator=rng)*1.8-.9).repeat(1, 5, 1)
        op, wall = exam(8, 42206, 4)
        walls = torch.stack([exam(8, 42206, w)[1] for w in range(len(WORLDS))]+[uniform(wall)], 1)
        with closing(GPU()) as gpu:
            for start in (16, 48):
                traces = torch.zeros(8, start, 6)
                traces[:4, 11] = torch.tensor([13., 10., 2., 0., 13., 1.])
                initial = bounds(traces, walls)
                cpu = forecast(*op, walls, initial, actions, 16, start, None)
                result = forecast(*op, walls, initial, actions, 16, start, gpu)
                self.assertEqual(result.shape, (8, 80, 6, 3))
                self.assertEqual(cpu[..., 2].unique().tolist(), [0., 1.])
                torch.testing.assert_close(result[..., 0], cpu[..., 0], atol=.0001, rtol=.0001)
                torch.testing.assert_close(result[..., 1:], cpu[..., 1:], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
