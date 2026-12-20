"""不重跑长训练，检查信息隔离、两组对照和已保存的真实预测。"""

import json
import unittest

import torch

from experiment import RUNS, STEPS, evaluate, make_exam
from model import BallJEPA, objective
from physics import CONTEXT, render, sample


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.exam = make_exam()

    def test_no_future_in_prediction(self):
        net = BallJEPA()
        frames = render(sample(6, torch.Generator().manual_seed(17)))
        expected = net(frames[:, :CONTEXT])
        frames[:, CONTEXT:] = torch.nan
        actual = net.forecast(net.encode(frames)[:, :CONTEXT])
        torch.testing.assert_close(actual, expected)

    def test_both_modules_learn(self):
        net = BallJEPA()
        batch = render(sample(12, torch.Generator().manual_seed(25)))
        objective(net, batch, True).backward()
        for block in [net.encoder, net.predictor]:
            self.assertTrue(all(p.grad.isfinite().all() and p.grad.abs().sum() > 0
                                for p in block.parameters()))

    def test_saved_runs(self):
        records = []
        for filename in ("demo", "plain"):
            data = json.loads((RUNS / (filename + ".json")).read_text(encoding="utf-8"))
            state = torch.load(RUNS / (filename + ".pt"), map_location="cpu", weights_only=True)
            self.assertEqual(state["step"], STEPS)
            self.assertEqual(state["mode"], data["mode"])
            net = BallJEPA()
            net.load_state_dict(state["model"])
            final, probe = evaluate(net, self.exam, state["step"])
            for name in ("normal", "fast", "std", "mse"):
                self.assertAlmostEqual(data["history"][-1][name], final[name], places=4)
            torch.testing.assert_close(state["probe"], probe)
            torch.testing.assert_close(torch.tensor(data["history"][-1]["paths"]),
                                       torch.tensor(final["paths"]), atol=2e-4, rtol=1e-5)
            records.append(data["history"])

        normal, plain = records
        self.assertEqual(normal[0], plain[0])
        self.assertLess(normal[-1]["normal"], normal[0]["normal"])
        self.assertLess(normal[-1]["normal"], plain[-1]["normal"])
        self.assertLess(plain[-1]["mse"], normal[-1]["mse"])
        self.assertLess(plain[-1]["std"], 0.01)
        self.assertNotEqual(normal[1]["update"]["before"], normal[1]["update"]["after"])


if __name__ == "__main__":
    unittest.main()
