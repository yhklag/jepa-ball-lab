"""第五课的候选动作、规划与执行隔离、命中判定和实录复算。"""

import json
import math
import unittest
from unittest.mock import patch

import torch

from lesson5 import RUNS, STEPS, audit, choose, evaluate, make_exam, outcome, predictor, simulate
from lesson5_world import ACTIONS, SCENES, TARGET_RADIUS, execute
from model import BallJEPA
from physics import FUTURE


class LessonFiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_actions_and_execution(self):
        self.assertEqual(ACTIONS[0], (0., 0.))
        self.assertEqual(len(ACTIONS), 65)
        for i, (dx, dy) in enumerate(ACTIONS[1:]):
            power = 0.35 * (1 + i // 16)
            angle = math.tau * (i % 16) / 16
            self.assertAlmostEqual(dx, power * math.cos(angle))
            self.assertAlmostEqual(dy, power * math.sin(angle))
        for scene, (start, velocity, _) in enumerate(SCENES):
            actual = [execute(scene, i)["xy"] for i in range(len(ACTIONS))]
            expected = simulate(torch.tensor(start).expand(len(ACTIONS), 2),
                                torch.tensor(velocity), torch.tensor(ACTIONS))
            torch.testing.assert_close(torch.tensor(actual), expected, atol=1e-5, rtol=1e-6)
        for args in ((-1, 0), (0, len(ACTIONS)), (len(SCENES), 0), (0, True)):
            with self.assertRaises(ValueError):
                execute(*args)

    def test_goal_changes_selection(self):
        paths = torch.zeros(3, 2, FUTURE, 2)
        paths[:, :, -1] = torch.tensor([[8., 12.], [16., 12.]])
        goals = torch.tensor([[9., 12.], [14., 12.], [12., 12.]])
        # 只换目标，不动预测。最后一题等距，选择编号更小的动作。
        self.assertEqual(choose(paths, goals).tolist(), [0, 1, 0])

    def test_choice_before_execution(self):
        start = torch.tensor([[12., 16.]])
        exam = dict(position=start, velocity=torch.zeros_like(start), goals=start)
        actions = torch.tensor([[0., 0.], [0.5, 0.]])
        # 真正能命中的是不推。故意让模型推荐错误动作，执行时不能偷看正确答案改选。
        paths = torch.zeros(1, 2, FUTURE, 2)
        paths[0, 1, -1] = start[0]
        with patch("lesson5.imagine", return_value=paths), patch("lesson5.simulate", wraps=simulate) as push:
            result = evaluate(None, None, actions, None, exam)
        push.assert_called_once()
        torch.testing.assert_close(push.call_args.args[2], actions[1:])
        self.assertEqual((result["expected"], result["hits"]), (1, 0))
        self.assertAlmostEqual(result["distance"], 6.)

    def test_finish_and_audit(self):
        paths = torch.zeros(3, FUTURE, 2)
        paths[:, :, 0] = TARGET_RADIUS + 1
        paths[:2, 2, 0] = 0
        paths[0, -1, 0] = TARGET_RADIUS
        result = outcome(paths, torch.zeros(3, 2))
        self.assertEqual((result["hits"], result["passed"]), (1, 1))
        exam = dict(position=torch.tensor([[12., 16.]]).repeat(3, 1), velocity=torch.zeros(3, 2),
                    goals=torch.tensor([[12., 16.], [18., 16.], [30., 16.]]))
        # 三个终点为 x=12、18、6。随机推只考虑后两个，第三个目标始终不可达。
        stats = audit(exam, torch.tensor([[0., 0.], [0.5, 0.], [-0.5, 0.]]))
        self.assertEqual(stats["still"]["hits"], 1)
        self.assertAlmostEqual(stats["randomRate"], 1 / 6)
        self.assertAlmostEqual(stats["randomDistance"], 10.)
        self.assertEqual(stats["reachable"], 2)
        self.assertAlmostEqual(stats["closest"], 4.)

    def test_saved_run(self):
        run = json.loads((RUNS / "lesson5.json").read_text(encoding="utf-8"))
        state = torch.load(RUNS / "lesson5.pt", map_location="cpu", weights_only=True)
        last = run["history"][-1]
        self.assertEqual((state["step"], last["step"]), (STEPS, STEPS))
        net, encoder = predictor(), BallJEPA()
        net.load_state_dict(state["predictor"])
        encoder.encoder.load_state_dict(state["encoder"])
        exam, actions = make_exam(), torch.tensor(ACTIONS)
        self.assertEqual(run["scenes"], exam["scenes"])
        torch.testing.assert_close(torch.tensor(run["actions"]), actions)
        measured = evaluate(net, encoder.encode(exam["images"]), actions, state["probe"], exam)
        for key in ("hits", "passed", "expected", "distance", "error"):
            self.assertAlmostEqual(measured[key], last[key], places=4)
        torch.testing.assert_close(torch.tensor(measured["paths"]), torch.tensor(last["paths"]),
                                   atol=2e-4, rtol=1e-5)
        stats = audit(exam, actions)
        self.assertEqual(stats["reachable"], run["audit"]["reachable"])
        self.assertLessEqual(measured["hits"], stats["reachable"])
        self.assertAlmostEqual(stats["randomRate"], run["audit"]["randomRate"])


if __name__ == "__main__":
    unittest.main()
