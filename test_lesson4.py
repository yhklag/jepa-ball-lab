"""第四课的同一开场、物理干预、条件信息与实录检查。"""

import json
import unittest
from unittest.mock import Mock

import torch

from lesson4 import (CUES, KICK, KICK_TIME, NORMAL, RUNS, STEPS, WALL, WIDTH,
                     effects, evaluate, generator, inputs, make_exam, objective,
                     predict, predictor, score, worlds)
from model import BallJEPA, DIM
from physics import CONTEXT, FUTURE, RADIUS, SIZE, render


class LessonFourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.past, cls.future, cls.hit = worlds(256, generator(44))

    def test_shared_history(self):
        expected = render(self.past)
        edge = (SIZE - WIDTH) // 2
        expected[:, :, :, edge:-edge] = 0
        torch.testing.assert_close(inputs(self.past), expected)
        self.assertTrue((expected[:, :3].amax((-1, -2)) > 0).all())
        self.assertTrue((expected[:, 3] == 0).all())
        self.assertTrue(((self.future >= RADIUS) & (self.future <= SIZE - RADIUS)).all())
        velocity = self.past[:, -1] - self.past[:, -2]
        free = self.past[:, -1:] + torch.arange(1, FUTURE + 1)[:, None] * velocity[:, None]
        torch.testing.assert_close(self.future[:, 0], free, atol=2e-5, rtol=1e-5)

    def test_wall_contact_and_reflection(self):
        free, wall, _ = self.future.unbind(1)
        normal = torch.tensor(NORMAL)
        self.assertTrue(((self.hit > 1) & (self.hit < FUTURE - 1)).all())
        before = torch.arange(1, FUTURE + 1) <= self.hit[:, None]
        torch.testing.assert_close(wall[before], free[before])
        incoming = free[:, 0] - self.past[:, -1]
        center = self.past[:, -1] + incoming * self.hit[:, None]
        distance = (torch.tensor(WALL) - center) @ normal
        torch.testing.assert_close(distance, torch.full_like(distance, RADIUS))
        outgoing = wall[:, -1] - wall[:, -2]
        torch.testing.assert_close(outgoing @ normal, -(incoming @ normal))
        tangent = torch.tensor([-normal[1], normal[0]])
        torch.testing.assert_close(outgoing @ tangent, incoming @ tangent)
        # 从反射段倒推应回到同一个接触点，不能把碰撞时间舍入到整帧。
        back = wall[:, -1] - outgoing * (FUTURE - self.hit[:, None])
        torch.testing.assert_close(back, center, atol=5e-5, rtol=0)

    def test_impulse(self):
        free, _, kick = self.future.unbind(1)
        torch.testing.assert_close(kick[:, :KICK_TIME], free[:, :KICK_TIME])
        dv = (kick - free).diff(dim=1)[:, KICK_TIME - 1:]
        torch.testing.assert_close(dv, torch.tensor([0., KICK]).expand_as(dv))

    def test_cues_and_shared_unknown(self):
        z = torch.randn(2, CONTEXT, DIM)
        spy = Mock(return_value=torch.zeros(2, 4, FUTURE * DIM))
        predicted = predict(spy, z)
        supplied = spy.call_args.args[0]
        self.assertEqual(tuple(CUES), ("free", "wall", "kick", "unknown"))
        torch.testing.assert_close(supplied[:, :, :-4], z.flatten(1)[:, None].expand(-1, 4, -1))
        torch.testing.assert_close(supplied[:, :, -4:], torch.eye(4).expand(2, -1, -1))
        # 已告知的三个答案全对，未知的同一份预测必须与三种未来分别比较。
        predicted[:, 1] = 3
        predicted[:, 2] = 6
        predicted[:, 3] = 3
        self.assertAlmostEqual(objective(predicted, predicted[:, :3]).item(), 3.)
        blind = self.future[:, :1].expand_as(self.future)
        self.assertTrue((effects(blind) == 0).all())
        self.assertAlmostEqual(score(blind, self.future)["effect"][1], 9.5, places=4)
        reversed_effect = 2 * blind - self.future
        self.assertAlmostEqual(score(reversed_effect, self.future)["effect"][1], 19., places=4)

    def test_saved_run(self):
        run = json.loads((RUNS / "lesson4.json").read_text(encoding="utf-8"))
        state = torch.load(RUNS / "lesson4.pt", map_location="cpu", weights_only=True)
        last = run["history"][-1]
        self.assertEqual(state["step"], STEPS)
        self.assertEqual(last["step"], STEPS)
        net, encoder = predictor(), BallJEPA()
        net.load_state_dict(state["predictor"])
        encoder.encoder.load_state_dict(state["encoder"])
        exam = make_exam()
        measured = evaluate(net, encoder.encode(exam["images"]), state["probe"], exam)
        for mode in ("known", "unknown"):
            for key in ("position", "effect", "avg"):
                torch.testing.assert_close(torch.tensor(measured[mode][key]),
                                           torch.tensor(last[mode][key]), atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(torch.tensor(measured["paths"]), torch.tensor(last["paths"]),
                                   atol=2e-4, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
