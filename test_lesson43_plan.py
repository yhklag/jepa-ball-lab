"""第 43 课。逐方向核对联合速度约束，复核 CPU 与 OpenCL 的四个规划分量。"""
from contextlib import closing
import os
import unittest

import torch

from lesson36_world import limit
from lesson40_world import exam, move
from lesson41_sense import measure
from lesson42_search import _solve
from lesson43_plan import GPU, constraints, forecast, history_events
from physics import render


def tangent_history():
    return torch.tensor([[(t, edge+v*abs(t)) for t in (16., -32., 48.)]
                         for edge in (10., 22.) for v in (-.078125, .078125)])


class Lesson43Plan(unittest.TestCase):
    def test_long_history_and_many_future_encounters(self):
        # 第72课种子72203的回退分支曾在第38次相遇越界。构造连续反弹，和宽缓冲区对照。
        p, v = torch.tensor([[4., 16.]]), torch.tensor([[10., 0.]])
        packed = torch.zeros(1, 2, 8+2*29)
        packed[:, :, :8] = torch.tensor([16., 12., 20., 0., 0., 0., 0., 29.])
        packed[:, :, 8::2] = torch.arange(1., 30.)
        packed[:, :, 9::2] = 16.
        actions = torch.zeros(1, 5, 2)
        result = forecast(p, v, p, packed, actions, 48, None)
        wide = torch.nn.functional.pad(packed, (0, 64))
        torch.testing.assert_close(result, forecast(p, v, p, wide, actions, 48, None))
        self.assertTrue(result.isfinite().all())
    def test_constraints_against_interval_solver(self):
        # 正时间为反弹，负时间为穿过。包括首尾穿过、穿过在反弹之前或之后及未知板长。
        rows = [[], [(7., 15.)], [(-8., 11.), (-28., 23.7)],
                [(-20.5, 11.7), (50., 13.55)], [(12., 10.9), (-37., 12.8)],
                [(9., 22.9), (-29., 24.6)], [(-11., 22.8), (39., 24.9)],
                [(-8., 10.9), (-24., 23.5), (40., 13.6), (56., 26.)],
                [(11., 13.), (-38., 15.), (64., 12.)]]
        # 将每组上下镜像，交换速度方向和上下沿。填充的无效事件不得参与求解。
        rows += [[(t, 32-y) for t, y in row] for row in rows]
        events = torch.full((len(rows), 8, 2), 99.)
        count = torch.tensor([len(row) for row in rows])
        for i, row in enumerate(rows):
            if row:
                events[i, :len(row)] = torch.tensor(row)
        reject, shrink = constraints(events, count)
        for i, row in enumerate(rows):
            with self.subTest(events=row):
                pairs = events[i, :len(row)].tolist()
                spans = _solve([(t, y) for t, y in pairs if t > 0],
                               [(-t, y) for t, y in pairs if t < 0])
                self.assertEqual(bool(reject[i]), not spans)
                expected = 1-sum(b-a for a, b in spans)/.066
                self.assertAlmostEqual(float(shrink[i]), expected, delta=3e-6)

    def test_middle_pass_cannot_touch_an_edge(self):
        # 三点共线。若 16 和 48 帧均反弹，则 32 帧必在板内或恰好擦边，不能穿过。
        reject, shrink = constraints(tangent_history(), torch.full((4,), 3))
        self.assertTrue(reject.all() and (shrink == 1).all())

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu_forecast(self):
        rng = torch.Generator().manual_seed(43206)
        actions = limit(2.8*torch.rand(8, 16, 2, generator=rng)-1.4).repeat(1, 5, 1)
        (p, v, goal), wall = exam(8, 43206, 4)
        walls = torch.stack([exam(8, 43206, w)[1] for w in (4, 4, 4, 0, 1, 3)], 1)
        walls[:, 1, 3] *= -1
        walls[:, 2, 1:3] = torch.tensor([9.4, 22.6])
        trace = []
        delay = torch.zeros(8, dtype=torch.long)
        with closing(GPU()) as gpu:
            for start, end in ((0, 16), (16, 48)):
                impulse = limit(torch.stack([torch.sign(16-p[:, 0])*1.35, v[:, 1]], 1)-v)
                path = move(p, v, wall, start, end-start, impulse, delay)[0]
                p, v, observations = measure(p, v, render(path), impulse, delay)
                trace.append(observations)
                packed = history_events(torch.cat(trace, 1), walls)
                if end == 48:
                    # 让四个擦边案例也进入显卡的穿过约束分支。
                    packed[:4, 0, 7] = 3
                    packed[:4, 0, 8:14] = tangent_history().flatten(1)
                cpu = forecast(p, v, goal, packed, actions, end, None)
                gpu_out = forecast(p, v, goal, packed, actions, end, gpu)
                self.assertEqual(cpu.shape, (8, 80, 6, 4))
                self.assertEqual(cpu[..., :3, 2].unique().tolist(), [0., 1.])
                self.assertTrue(((cpu[..., 3] > .01) & (cpu[..., 3] < .99)).any())
                torch.testing.assert_close(gpu_out[..., 0], cpu[..., 0], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(gpu_out[..., 1:3], cpu[..., 1:3], atol=0, rtol=0)
                torch.testing.assert_close(gpu_out[..., 3], cpu[..., 3], atol=2e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
