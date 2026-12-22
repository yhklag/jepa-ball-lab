import json
import unittest

import torch

import lesson16 as lab
from lesson16 import world, generator, history, render


class DynamicStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net, cls.meta = lab.learned()

    def test_rank_controls(self):
        for mode, expected in (("none", 0), ("spin", 1), ("drag", 1), ("both", 2)):
            _, panel, _, _ = world.calibration(192, generator(160016), mode)
            rank, _ = lab.dimension(lab.measure(render(panel)))
            self.assertEqual(rank, expected)
        self.assertGreater(self.meta["share"], .95)
        self.assertLess(self.meta["losses"][-1][1], self.meta["losses"][0][1])

    def test_unseen_future_does_not_change_belief_or_forecast(self):
        scene = world.scenes(4, generator(733))
        past = render(history(scene["path"][:, 0], scene["velocity"]))
        seen = render(scene["path"][:, 1:])
        a = lab.predict(self.net, past, seen, scene["push"])
        cut = 13
        seen[:, cut:] = seen[:, cut:].flip(1)
        b = lab.predict(self.net, past, seen, scene["push"])
        for x, y in zip(a[:2], b[:2]):
            torch.testing.assert_close(x[:, :cut + 1], y[:, :cut + 1])
        for method in lab.METHODS:
            torch.testing.assert_close(a[2][method][:, :cut + 1], b[2][method][:, :cut + 1])
        self.assertFalse(torch.equal(a[0][:, cut + 1:], b[0][:, cut + 1:]))

    def test_labels_only_score_predictions(self):
        scene = world.scenes(6, generator(3201))
        a = lab.evaluate(scene)
        for key in ("spin", "drag", "hit", "reverse", "change"):
            scene[key].zero_()
        b = lab.evaluate(scene)
        for idx in (0, 1):
            torch.testing.assert_close(a[idx], b[idx])
        for k in lab.METHODS:
            torch.testing.assert_close(a[2][k], b[2][k])
            self.assertTrue(((a[2][k] >= lab.RADIUS) & (a[2][k] <= lab.SIZE - lab.RADIUS)).all())

    def test_no_motion_keeps_a_broad_belief(self):
        xy = torch.full((1, 12, 2), 16.)
        spin, drag, _ = lab.track(self.net, render(xy[:, :4]), render(xy[:, 4:]), torch.zeros_like(xy[:, 4:]))
        self.assertGreater(float(spin[0, -1, 2] - spin[0, -1, 1]), 2.)
        self.assertGreater(float(drag[0, -1, 2] - drag[0, -1, 1]), .10)

    def test_saved_run_and_fair_baseline(self):
        result = lab.run_experiment(73)
        stored = json.loads((lab.RUNS / "lesson16.json").read_text("utf8"))
        self.assertEqual(len(result["forecasts"]), 35)
        self.assertEqual(result["events"], stored["events"])
        for forecast in result["forecasts"][:5]:
            self.assertEqual(forecast["online"], forecast["fixed"])
        self.assertEqual(result["exam"]["windows"], 256 * 35)
        for k in lab.METHODS:
            pred = torch.tensor([row[k][-1] for row in result["forecasts"]])
            truth = torch.tensor(result["path"][6:])
            actual = torch.tensor([row["error"][k] for row in result["forecasts"]])
            torch.testing.assert_close((pred - truth).norm(dim=-1), actual, atol=1e-5, rtol=1e-5)
            self.assertAlmostEqual(result["exam"]["errors"][k], stored["exam"]["errors"][k], places=4)
        self.assertLess(result["exam"]["errors"]["online"], result["exam"]["errors"]["fixed"])
        self.assertLess(result["exam"]["errors"]["online"], result["exam"]["errors"]["spinOnly"])


if __name__ == "__main__":
    unittest.main()
