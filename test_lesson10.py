"""第十课的隐藏动力学与在线学习。"""

import unittest
from unittest.mock import patch

import torch

import lesson10
from lesson3 import generator
from lesson4 import frozen_encoder
from physics import CONTEXT, FUTURE, render, rollout


class LessonTenTests(unittest.TestCase):
    def test_elastic_world_and_future_hits(self):
        # 分别在第 1、4、15、16 帧触墙。预测窗口为第 4 到第 15 帧。
        pos = torch.tensor([[30., 12.], [27., 12.], [16., 12.], [15., 12.]])
        vel = torch.tensor([[1., 0.]]).expand_as(pos)
        xy, hits = lesson10.rollout(pos, vel)
        torch.testing.assert_close(xy, rollout(pos, vel, CONTEXT + FUTURE))
        torch.testing.assert_close(hits, torch.tensor([False, True, True, False]))

    def test_force_and_drag(self):
        pos = torch.tensor([[16., 16.]])
        vel = torch.tensor([[-.5, .75]])
        force = (.125, -.25)
        xy, hits = lesson10.rollout(pos, vel, force=force, drag=.25)
        # 阻力每帧保留 75% 的速度，持续推力使速度趋于 force / 0.25。
        terminal = torch.tensor(force) / .25
        t = torch.arange(CONTEXT + FUTURE)[:, None]
        expected = pos + t * terminal + 3 * (1 - .75 ** t) * (vel - terminal)
        torch.testing.assert_close(xy[0], expected)
        self.assertFalse(hits.any())

    def test_restitution_only_changes_normal_motion(self):
        pos = torch.tensor([[29., 8.], [3., 8.]])
        vel = torch.tensor([[2., .5], [-2., .5]])
        xy, _ = lesson10.rollout(pos, vel, restitution=.5)
        # 越界的 0.6 像素只弹回 0.3，随后法向速率减半，切向不变。
        torch.testing.assert_close(xy[:, 1], torch.tensor([[30.1, 8.5], [1.9, 8.5]]))
        torch.testing.assert_close(xy[:, 2], torch.tensor([[29.1, 9.], [2.9, 9.]]))

    def test_online_update_and_replay(self):
        base, _ = frozen_encoder()
        before = {k: v.clone() for k, v in base.state_dict().items()}
        pair = {k: lesson10.learner(base) for k in ("plain", "replay")}
        pos, vel = lesson10.initial(6, generator(10001))
        frames = render(lesson10.rollout(pos, vel, drag=.14)[0])
        memory = base.encode(render(rollout(pos, vel, CONTEXT + FUTURE)))
        expected = (base(frames[:, :CONTEXT]) - base.encode(frames[:, CONTEXT:])).square().mean()
        losses = lesson10.learn_batch(base, pair, frames, memory, generator(10002))

        # 训练前两份副本只看相同过去。训练后复习项使两份梯度不同。
        plain, replay = pair["plain"][0], pair["replay"][0]
        for name, (net, _) in pair.items():
            self.assertAlmostEqual(losses[name], expected.item())
            self.assertFalse(torch.equal(net[0].weight, base.predictor[0].weight))
        self.assertFalse(torch.equal(plain[0].weight.grad, replay[0].weight.grad))
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        torch.testing.assert_close(base.state_dict(), before, atol=0, rtol=0)

    def test_exam_size_does_not_change_learning(self):
        # 缩小实验，只改考卷规模，逐步学习误差应完全一致。
        with patch.multiple(lesson10, STEPS=1, BATCH=4, MEMORY=8), patch("torch.set_num_threads"):
            with patch.object(lesson10, "TEST_SIZE", 8):
                first = lesson10.run_experiment(10003)
            with patch.object(lesson10, "TEST_SIZE", 16):
                second = lesson10.run_experiment(10003)
        self.assertNotEqual(first["count"], second["count"])
        self.assertEqual(first["losses"], second["losses"])
        self.assertEqual(first["history"][-2]["world"], "mixed")
        self.assertEqual(first["history"][-1]["world"], "old")


if __name__ == "__main__":
    unittest.main()
