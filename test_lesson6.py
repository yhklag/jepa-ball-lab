"""第六课的开环对照、干扰时序和闭环观测。"""

import unittest
from unittest.mock import patch

import torch

from lesson5 import history, simulate
from lesson5_world import ACTIONS, SCENES
from lesson6 import decide, evaluate, roll, run_scene
from physics import render


class LessonSixTests(unittest.TestCase):
    def test_clean_matches_lesson_five(self):
        for scene, (start, speed, goal) in enumerate(SCENES):
            trial = run_scene(scene, goal, 1, 2, 0.)
            first = trial["plans"][0]["id"]
            expected = simulate(torch.tensor([start]), torch.tensor([speed]),
                                torch.tensor([ACTIONS[first]]))
            torch.testing.assert_close(torch.tensor(trial["single"]["xy"]), expected[0],
                                       atol=2e-5, rtol=1e-6)
            self.assertEqual(trial["script_ids"], [p["id"] for p in trial["plans"]])
            self.assertEqual(trial["script"], trial["mpc"])

    def test_unannounced_impulse(self):
        goal = SCENES[0][2]
        clean = run_scene(0, goal, 1, 2, 0.)
        for when in (1, 5, 9):
            trial = run_scene(0, goal, when, 2, 1.)
            self.assertEqual(trial["script_ids"], clean["script_ids"])
            before = when // 4 + 1
            self.assertEqual(trial["plans"][:before], clean["plans"][:before])
            for key in ("single", "script", "mpc"):
                xy, base = trial[key]["xy"], clean[key]["xy"]
                self.assertEqual(xy[:4], trial["single"]["xy"][:4])
                self.assertEqual(xy[:when], base[:when])
                # 在这个开场，受力后的第一帧不会撞墙，三组都应向下偏移一像素。
                delta = torch.tensor(xy[when]) - torch.tensor(base[when])
                torch.testing.assert_close(delta, torch.tensor([0., 1.]))
            if when == 9:
                self.assertEqual(trial["script"], trial["mpc"])

    @torch.no_grad()
    def test_feedback_uses_recent_frames(self):
        pos, vel, goal = [torch.tensor([v]) for v in SCENES[0]]
        first = decide(render(history(pos, vel)), goal, 12)
        with patch("lesson6.decide", wraps=decide) as observe:
            path, plans = roll(pos, vel, goal, first, 1, torch.tensor([[0., 1.]]))
        self.assertEqual([p.shape[1] for _, p, _ in plans], [12, 8, 4])
        for _, forecast, coast in plans:
            self.assertTrue((torch.linalg.norm(forecast[:, -1] - goal, dim=1) <= coast + 1e-5).all())
        self.assertEqual(observe.call_count, 2)
        for call, t in zip(observe.call_args_list, (4, 8)):
            images, target, remaining = call.args
            torch.testing.assert_close(images, render(path[:, t - 4:t]))
            torch.testing.assert_close(target, goal)
            self.assertEqual(remaining, 12 - t)

    def test_paired_results(self):
        clean, early, middle, late = evaluate()
        for row in (clean, early, middle, late):
            self.assertEqual(row["mpc"]["hits"] - row["single"]["hits"],
                             row["rescued"] - row["lost"])
        for key in ("single", "script"):
            self.assertGreater(early["mpc"]["hits"], early[key]["hits"])
        self.assertEqual(late["mpc"], late["script"])


if __name__ == "__main__":
    unittest.main()
