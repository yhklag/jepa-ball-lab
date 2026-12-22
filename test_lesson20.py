"""第二十课的因果性、记忆范围、旧指令对照、回放和 GPU 检验。"""
import json
import os
import unittest

import torch

import lesson20 as lab
from lesson20_train import precise_gpu, shuffled_prefix
from lesson20_world import GROUPS, STEPS, scenes
from lesson3 import generator


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        states = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)
        cls.nets = []
        for i, state in enumerate(states):
            model = lab.MemoryNet(i)
            model.load_state_dict(state)
            cls.nets.append(model.eval())
        cls.encoder = lab.frozen_encoder()[0]

    def test_only_old_command_differs(self):
        n = 32
        for delay in (5, 8):
            xy, u = scenes(n, 200, pair_delay=delay)
            changed = (u[:n] != u[n:]).any(-1)
            self.assertTrue((changed.sum(1) == 1).all())
            self.assertTrue(changed[:, STEPS - 1 - delay].all())
            self.assertTrue(torch.equal(xy[:n, :-1], xy[n:, :-1]))
            self.assertTrue(((xy[:n, -1] - xy[n:, -1]).norm(dim=-1) > 0).all())
            x = lab.tokens(*lab.camera(self.encoder, xy), u)
            with torch.no_grad():
                for i, net in enumerate(self.nets):
                    ends = net(x)[1][:, -1]
                    gap = (ends[:n] - ends[n:]).norm(dim=-1).mean()
                    if i < 2:
                        self.assertLess(gap, 1e-5)
                    else:
                        self.assertGreater(gap, .05)

    def test_hidden_targets_and_local_displacement(self):
        xy, u = scenes(8, 202)
        z, pos = lab.camera(self.encoder, xy)
        x = lab.tokens(z, pos, u)
        torch.testing.assert_close(x[..., -2:], u)
        torch.testing.assert_close(x[:, 1:, -4:-2], pos[:, :-1].diff(dim=1))
        z[:, -1] = pos[:, -1] = float("nan")
        torch.testing.assert_close(lab.tokens(z, pos, u), x)

    @torch.no_grad()
    def check_causality(self, nets, x):
        for model in nets:
            whole = model(x)
            for t in (1, 3, 4, 12, 23, 31):
                before = model(x[:, :t])
                for part, full in zip(before, whole, strict=True):
                    torch.testing.assert_close(part, full[:, :t], atol=2e-5, rtol=1e-4)

    def test_causal_prefix_and_windows(self):
        xy, u = scenes(6, 100)
        x = lab.tokens(*lab.camera(self.encoder, xy), u)
        self.check_causality(self.nets, x)
        with torch.no_grad():
            for net, keep in zip(self.nets[:2], [1, 4], strict=True):
                old = net(x)[1][:, -1]
                modified = x.clone()
                modified[:, :-keep] = 0
                torch.testing.assert_close(net(modified)[1][:, -1], old)

    def test_shuffle_only_earlier_actions(self):
        x = torch.randn(16, STEPS, lab.INPUT, generator=generator(80))
        y = shuffled_prefix(x, 20, generator(2))
        self.assertEqual(y.size(1), 21)
        torch.testing.assert_close(y[:, :, :-2], x[:, :21, :-2])
        torch.testing.assert_close(y[:, -4:], x[:, 17:21])
        self.assertFalse(torch.equal(x[:, :17, -2:], y[:, :17, -2:]))
        for a, b in zip(x[:, :17, -2:], y[:, :17, -2:], strict=True):
            torch.testing.assert_close(a[a[:, 0].argsort()], b[b[:, 0].argsort()])

    def test_training_cannot_read_future(self):
        for i in range(4):
            net = lab.MemoryNet(i).train()
            x = torch.randn(3, STEPS, lab.INPUT, generator=generator(991), requires_grad=True)
            dz, move = net(x)
            derivative, = torch.autograd.grad(dz[:, 15].sum() + move[:, 15].sum(), x)
            self.assertEqual(derivative[:, 16:].count_nonzero(), 0)
            self.assertGreater(derivative[:, 15].count_nonzero(), 0)

    def test_unseen_environments(self):
        # 用相同开场和发令，独立按画面检查延迟、锁定和回声。
        n = 64
        xy, u = scenes(n, 1003, "delay")
        echo, same = scenes(n, 1003, "echo")
        torch.testing.assert_close(u, same)
        lock, _ = scenes(n, 1003, "lock")
        pause = (lock.diff(dim=1) == 0).all(-1).sum(1)
        self.assertEqual(set(pause.tolist()), {7, 8})
        # 首步不可能接触墙壁。回声在这一帧仅有一半冲量。
        torch.testing.assert_close(echo[:, 1] - xy[:, 1], .44 * u[:, 0], atol=3e-6, rtol=1e-5)
        self.assertEqual(set(GROUPS), {"id", "delay", "period", "lock", "echo"})

    def test_replay(self):
        data = json.loads((lab.RUNS / "lesson20.json").read_text("utf8"))
        actual = lab.run_experiment(data["seed"])
        self.assertEqual(len(data["exam"]["training"]), 12)
        self.assertEqual(len(self.nets), 4)
        for a, b in zip(data["pairs"], actual["pairs"], strict=True):
            torch.testing.assert_close(torch.tensor(a["pred"]), torch.tensor(b["pred"]), atol=1e-4, rtol=1e-5)
        for row in data["exam"]["rows"]:
            for i in (0, 1):
                self.assertAlmostEqual(row["error"][i], row["shuffled"][i], places=5)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    @torch.no_grad()
    @precise_gpu()
    def test_cuda_causal_and_pixel_predictions(self):
        from copy import deepcopy

        xy, u = scenes(12, 162)
        x = lab.tokens(*lab.camera(self.encoder, xy), u)
        x_gpu = lab.tokens(*lab.camera(deepcopy(self.encoder).cuda(), xy.cuda()), u.cuda())
        gpu = [deepcopy(net).cuda() for net in self.nets]
        self.check_causality(gpu, x_gpu)
        for cpu, cuda in zip(self.nets, gpu, strict=True):
            torch.testing.assert_close(cpu(x)[1], cuda(x_gpu)[1].cpu(), atol=2e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
