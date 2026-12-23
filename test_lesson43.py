"""第四十三课的证据门槛、预算与停止行为。"""
import unittest

import torch

from lesson36_world import LIMIT, judge
from lesson43 import answer, counterfactual, describe, exam, interactive, play, uniform


class ControlTest(unittest.TestCase):
    def test_withhold_instead_of_labeling_a_possible_uniform_motion(self):
        state = dict(prob=torch.tensor([[0., 0., 0., .02, .98]]*4),
                     located=torch.tensor([True, True, True, False]),
                     exists42=torch.tensor([False, True, False, False]),
                     exists=torch.tensor([True, False, False, False]))
        self.assertEqual(answer(state, 0).tolist(), [4]*4)
        for policy in (1, 2, 3):
            self.assertEqual(answer(state, policy).tolist(), [-1, -1, 4, -1])

    def test_real_decisions(self):
        models = interactive()
        for seed, goal, expected in ((3, [7, 23], False), (48, [24, 18], True)):
            (p, v, _), w = exam(1, seed, 4)
            op = p, v, p.new_tensor([goal])
            probe, trade = [play(models, op, w, policy) for policy in (2, 3)]
            self.assertTrue(torch.equal(probe["path"][:, :48], trade["path"][:, :48]))
            last = trade["steps"][-1]
            self.assertEqual(bool(last["stop"]), expected)
            torch.testing.assert_close(last["value"], last["evidence"]-.20*last["cost"])
            self.assertTrue(torch.equal(last["stop"], last["value"] < 0))
            self.assertFalse(probe["steps"][-1]["stop"].any())
            self.assertEqual(len(trade["steps"]), 3)
            for start, s in zip((0, 16, 48), trade["steps"], strict=True):
                self.assertIn(int(s["at"])-start, (0,) if start == 0 else (0, 4, 8, 12, 16))
                self.assertLessEqual(float(s["action"].norm()), LIMIT+1e-5)
            replay, diff = counterfactual(op, w, trade)
            self.assertEqual(replay.shape, (1, 80, 2))
            self.assertEqual(int(diff), 0)
            self.assertEqual(bool(trade["hit"]), bool(judge(replay, op[2])[0]))
            demo = describe(trade, op, uniform(w), 3)
            self.assertTrue(demo["reads"][2]["rivalWalls"])
            self.assertEqual(demo["steps"][2]["stop"], expected)
            self.assertEqual(len(demo["path"]), 80)
            if expected:
                self.assertTrue(trade["hit"])
                self.assertFalse(probe["hit"])
            else:
                self.assertTrue(torch.equal(probe["path"], trade["path"]))


if __name__ == "__main__":
    unittest.main()
