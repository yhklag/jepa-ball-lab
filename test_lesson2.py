"""第二课的配对、时序、评分和已保存模型检查。"""

import json
import unittest
from unittest.mock import Mock

import torch

from lesson2 import (BG, DIM_BALL, MODES, RUNS, STEPS, T, evaluate, generator,
                     make_exam, make_trials, opposite, texture, training_batch)
from model import BallJEPA, DIM
from physics import CONTEXT, FUTURE, render


class LessonTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_paired_training(self):
        fixed, shuffled = training_batch([generator(i) for i in (1, 2, 3)])
        self.assertTrue(torch.equal(fixed[:, 0], shuffled[:, 0]))
        # 两组所有高于背景上限的像素（含干扰物）都必须相同。
        self.assertTrue(torch.equal(fixed.clamp_min(BG), shuffled.clamp_min(BG)))
        self.assertFalse(torch.equal(fixed[:, 1:], shuffled[:, 1:]))
        # 每个 8 × 8 背景块至少有一处没被球盖住。
        tiles = fixed.reshape(len(fixed), T, 4, 8, 4, 8).amin((3, 5))
        self.assertTrue(torch.equal(tiles, tiles[:, :1].expand_as(tiles)))

    def test_interventions_and_opposite_motion(self):
        a, b = opposite(32, generator(4))
        end = a[:, CONTEXT - 1]
        target = a[:, CONTEXT + 2] - end
        self.assertTrue((target.norm(dim=1) > 2).all())
        torch.testing.assert_close(b[:, CONTEXT + 2] - end, -target)
        torch.testing.assert_close(a[:, 0] - end, -target)
        # 把未来位置全部抹掉，考卷输入仍须只含前四帧。
        a[:, CONTEXT:] = b[:, CONTEXT:] = torch.nan
        cases, tiles, paths = make_trials(a, b, generator(5))
        self.assertTrue(torch.equal(cases["base"][:, -1], cases["reverse"][:, -1]))
        self.assertFalse(torch.equal(cases["base"][:, 0], cases["reverse"][:, 0]))
        noise = render(paths[:, :, :CONTEXT]).amax(0)
        bg1, bg2 = texture(tiles)
        ball = render(a[:, :CONTEXT])
        both = torch.maximum(ball, noise * DIM_BALL)
        torch.testing.assert_close(cases["base"], torch.maximum(both, bg1))
        torch.testing.assert_close(cases["swap"], torch.maximum(both, bg2))
        torch.testing.assert_close(cases["clean"], torch.maximum(ball, bg1))

    def test_scoring(self):
        exam = make_exam()
        # 只让 +3 帧动起来，第一对故意两次都向同一方向走，应判错。
        y = exam["calibration"]

        def encode(xy):
            return torch.nn.functional.pad(xy, (0, DIM - 2))

        net = Mock(side_effect=encode)
        net.encode.return_value = encode(y)
        forward, reverse = exam["pair"]
        f = forward[:, CONTEXT - 1:CONTEXT].expand(-1, FUTURE, -1).clone()
        r = f.clone()
        f[:, 2] = forward[:, CONTEXT + 2]
        r[:, 2] = reverse[:, CONTEXT + 2]
        r[0, 2] = forward[0, CONTEXT + 2]
        xy = exam["target"]
        exam["inputs"] = dict(base=xy, swap=xy + torch.tensor([3., 4.]), clean=xy,
                              forward=f, reverse=r)
        exam["example"] = {}
        scores, _ = evaluate(net, exam)
        self.assertEqual(scores["direction"], len(f) - 1)
        self.assertAlmostEqual(scores["drift"], 5., places=3)
        self.assertEqual(scores["distract"], 0.)
        self.assertLess(scores["error"], exam["still"])

    def test_saved_models(self):
        exam = make_exam()
        run = json.loads((RUNS / "lesson2.json").read_text(encoding="utf-8"))
        state = torch.load(RUNS / "lesson2.pt", map_location="cpu", weights_only=True)
        self.assertEqual(state["step"], STEPS)
        self.assertEqual(run["history"][-1]["step"], STEPS)
        self.assertEqual(run["history"][0]["fixed"], run["history"][0]["shuffle"])
        self.assertAlmostEqual(run["still"], exam["still"], places=4)
        for mode in MODES:
            net = BallJEPA()
            net.load_state_dict(state[mode]["model"])
            measured, probe = evaluate(net, exam)
            recorded = run["history"][-1][mode]
            torch.testing.assert_close(probe, state[mode]["probe"])
            for key in ("error", "swapped", "clean", "drift", "distract", "direction"):
                self.assertAlmostEqual(measured[key], recorded[key], places=4)
            for key, paths in measured["paths"].items():
                torch.testing.assert_close(torch.tensor(paths), torch.tensor(recorded["paths"][key]),
                                           atol=2e-4, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
