"""第三课的挡板、快慢配对、露面评分与权重回放检查。"""

import json
import unittest

import torch

from lesson3 import (BATCH, RUNS, STEPS, TEST_SIZE, crossings, emergence, evaluate,
                     generator, make_exam, score, split_cases, training_batch, width_ceiling)
from model import BallJEPA
from physics import CONTEXT, SIZE, render


class LessonThreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.exam = make_exam()

    def test_only_observations_are_masked(self):
        xy, widths = crossings(BATCH, generator(17))
        expected = render(xy)
        for frames, width in zip(expected, widths.tolist()):
            start = (SIZE - width) // 2
            frames[:CONTEXT, :, start:start + width] = 0
        actual = training_batch(generator(17))
        torch.testing.assert_close(actual, expected)
        self.assertTrue((actual[:, 3] == 0).all())

    def test_paired_inputs(self):
        exam = self.exam
        slow, fast = exam["observed"].chunk(2)
        self.assertTrue(torch.equal(*exam["widths"].chunk(2)))
        self.assertTrue((slow[:, :2] != fast[:, :2]).flatten(2).any(2).all())
        self.assertTrue(torch.equal(slow[:, 2:], fast[:, 2:]))
        self.assertTrue((slow[:, 2].amax((-1, -2)) > 0).all())
        self.assertTrue((slow[:, 3] == 0).all())
        later, earlier = exam["times"].chunk(2)
        self.assertTrue(((later > earlier) & (earlier > 1)).all())
        self.assertTrue(torch.equal(exam["hidden"].sum(1), exam["times"] - 1))

    def test_first_visible_pixel(self):
        # 板宽 8 时盖住第 12～19 列。球心还在板后，也可能已露出边缘。
        paths = torch.tensor([[[16., 16.], [18.5, 16.], [22., 16.]],
                              [[13.5, 16.], [16., 16.], [18.5, 16.]],
                              [[16., 16.], [16., 16.], [16., 16.]]])
        _, times, sides = emergence(paths, torch.tensor([8, 8, 8]))
        self.assertEqual(times.tolist(), [2, 1, 0])
        self.assertEqual(sides.tolist(), [1, -1, 0])

    def test_scoring(self):
        exam = self.exam
        n = 2 * TEST_SIZE
        path = exam["target"].clone()
        # 让六条例题全部漏报，正式成绩不应变化。
        for group in path.chunk(2):
            group[TEST_SIZE:] = SIZE / 2
        perfect = score(path, exam)
        self.assertEqual(perfect["times"], [0] * 6)
        self.assertEqual(perfect["hits"], n)
        self.assertEqual(perfect["error"], 0)
        # 正式题依次漏报、准时但错边、晚一帧、晚两帧。
        path[0] = SIZE / 2
        path[1, :, 0] = SIZE - path[1, :, 0]
        for delay in (1, 2):
            path[delay + 1, delay:] = exam["target"][delay + 1, :-delay]
        result = score(path, exam)
        self.assertEqual(result["absent"], 1)
        self.assertEqual(result["correct"], n - 2)
        self.assertEqual(result["hits"], n - 3)
        self.assertEqual(result["exact"], n - 4)
        self.assertEqual(result["ordered"], TEST_SIZE - 2)
        self.assertAlmostEqual(result["timing"], 3 / (n - 2))
        self.assertIsNone(score(path.fill_(SIZE / 2), exam)["timing"])

    def test_saved_run(self):
        run = json.loads((RUNS / "lesson3.json").read_text(encoding="utf-8"))
        state = torch.load(RUNS / "lesson3.pt", map_location="cpu", weights_only=True)
        self.assertEqual(state["step"], STEPS)
        self.assertEqual(run["history"][-1]["step"], STEPS)
        self.assertEqual(run["hidden"], int(split_cases(self.exam["hidden"])[0].sum()))
        self.assertEqual(run["ceiling"], width_ceiling(self.exam))
        net = BallJEPA()
        net.load_state_dict(state["model"])
        measured, probe = evaluate(net, self.exam)
        torch.testing.assert_close(probe, state["probe"])
        self.assertEqual(measured["repeat"]["ordered"], 0)
        for mode in ("full", "repeat"):
            expected = run["history"][-1][mode]
            for key in ("correct", "absent", "hits", "exact", "ordered", "times", "valid"):
                self.assertEqual(measured[mode][key], expected[key])
            for key in ("error", "timing"):
                self.assertAlmostEqual(measured[mode][key], expected[key], places=4)
            torch.testing.assert_close(torch.tensor(measured[mode]["paths"]),
                                       torch.tensor(expected["paths"]), atol=2e-4, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
