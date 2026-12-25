"""第75课。信息边界、训练配对、校准与干预。"""
import os
import unittest
from contextlib import closing

import torch

import lesson75_data as data
import lesson75_eval as job
import lesson75_value as value


class Learning(unittest.TestCase):
    def test_counterfactual_labels(self):
        y = torch.zeros(2, 2, 9, 3)
        y[0, 0, 0, 1] = 1
        y[0, 1, 8, 0] = 1
        y[1, 1, 1, 0] = 1
        ev = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [0, 1]]]).bool()
        order = torch.arange(9).repeat(2, 2, 1)
        b = dict(y=y, evidence=ev)
        labels = value.gate_labels(b, order)[:, 0]
        # 第九名能赢增加可解性，但未选中，不能虚报首选胜利。
        self.assertEqual(labels[0].tolist(), [0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
        order[0, 1] = order[0, 1].flip(0)
        self.assertTrue(value.gate_labels(b, order)[0, 0, 3])
        swapped = dict(y=y.flip(1), evidence=ev.flip(1))
        self.assertTrue(torch.equal(value.gate_labels(swapped, order.flip(1)).view(2, 2, 6),
                                    value.gate_labels(b, order).view(2, 2, 6).flip(1)))

    def test_equal_budget(self):
        x = torch.arange(256).view(128, 2)
        a, b, arm = value.mixed(dict(x=x, y=x+3), 75)
        self.assertEqual(int(arm.sum()), 64)
        self.assertTrue(torch.equal(a//2, torch.arange(128)))
        self.assertTrue(torch.equal(a+3, b))

    def test_matched_random(self):
        arm = torch.zeros(2, 11, dtype=torch.long)
        d = dict(arm=arm, order=torch.arange(9).repeat(2, 11, 1), choice=arm.clone(),
                 outcomes=torch.zeros(2, 2, 2, 9, dtype=torch.bool), plainNet=torch.zeros(2, 8),
                 strict=torch.zeros(2, 2, 11, dtype=torch.bool))
        d["outcomes"][0, 0, 1, 0] = d["outcomes"][1, 0, 1, 5] = True
        d["choice"][1, 10] = 5
        d["strict"][:, 1, 10] = True
        d["plainNet"][0, 1] = .1
        self.assertEqual(job.matched(d, torch.ones(2, dtype=torch.bool)),
                         dict(swaps=1, base=1, hard=2, plain=0, random=.5625))

    @unittest.skipUnless(job.NETWORK.is_file(), "请先训练第75课")
    def test_no_peeking(self):
        model = job.load_model()
        self.assertEqual(model["trainSeeds"], [l*1000+101 for l in range(61, 73)])
        previous = job.prev.load_model()
        op, _ = job.inputs(job.TEST[0], True)
        action, _, obs = data.candidates(tuple(t[:12] for t in op))
        self.assertEqual(obs.shape, (12, 25))
        simple = torch.arange(9).repeat(12, 2, 1)
        x = torch.randn(12, 2, 9, 49, generator=torch.Generator().manual_seed(75))
        first, _ = value.decide(model, previous, obs, x, simple)
        arm = first["arm"][:, 8]
        x[torch.arange(len(x)), 1-arm] += 8
        other, detail = value.decide(model, previous, obs, x, simple)
        self.assertTrue(torch.equal(first["arm"], other["arm"]))
        self.assertTrue(torch.equal(first["order"][:, 8:], other["order"][:, 8:]))
        self.assertTrue((detail[10]["p"][..., 2] <= detail[10]["p"][..., :2].amin(2)).all())
        identical = obs.clone()
        identical[:, 6:8] = identical[:, 8:10]
        self.assertFalse(value.gate(dict(model, threshold=-1.), identical)[0].any())

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "按配置跳过 AMD 实机")
    def test_gpu_interactive(self):
        from lesson75 import run_experiment
        with closing(job.GPU()) as gpu:
            scene = run_experiment(10, 4, [6, 18], 1, gpu=gpu)
        self.assertEqual(scene["backend"], "OpenCL")
        self.assertEqual(len(scene["plays"]), 11)
        for play in scene["plays"]:
            self.assertEqual(len(play["steps"]), 3)
            self.assertEqual(len(play["path"]), 80)
            p = play["plan"]
            self.assertEqual(play["strict"], p["choices"][p["choice"]]["passed"][1])
            self.assertEqual(p["choice"], p["order"][0])


if __name__ == "__main__":
    unittest.main()
