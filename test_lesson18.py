import json
import unittest

import torch

import lesson18 as lab
from lesson18 import old, world


class DoubtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_1070_replays_original_then_tests_a_new_angle(self):
        _, _, choices, real, reading, belief, _, truth, _ = old.evaluate(1070, 1)
        result = lab.run_experiment(1070)
        a, b, c = result["rounds"]
        j = int(choices["active"][0])
        self.assertEqual(a["action"], j)
        self.assertEqual(a["reading"], int(reading[0, j]))
        self.assertEqual(result["truth"], int(truth[0]))
        torch.testing.assert_close(torch.tensor(a["actual"]), real[0, j])
        torch.testing.assert_close(torch.tensor(a["old"]), belief[0, j, -1])
        self.assertGreater(a["old"][2], .99)
        self.assertTrue(a["expanded"] and not a["alarm"])
        self.assertEqual((a["count"], b["count"], c["count"]), (62, 70, 70))
        self.assertTrue(b["alarm"] and not b["abstain"])
        self.assertIn("-62°", b["proposal"])
        self.assertEqual(c["prediction"], lab.reading_text(c["reading"]))
        self.assertTrue(c["verified"])
        self.assertEqual(c["proposal"], b["proposal"])
        saved = json.loads((lab.RUNS / "lesson18.json").read_text("utf8"))
        for row, stored in zip(result["rounds"], saved["rounds"], strict=True):
            self.assertEqual(row["action"], stored["action"])
            self.assertAlmostEqual(row["raw"], stored["raw"], places=4)

    def test_same_candidate_must_pass_every_observation(self):
        obs = torch.tensor([[[.9, .001], [.002, .8], [.003, .003], [.001, .002]]])
        post, fit, _ = lab.summarize(obs, torch.arange(4), torch.ones(1, 4, dtype=torch.bool))
        self.assertAlmostEqual(float(fit), .003)
        self.assertLess(float(fit), lab.THRESHOLD)
        torch.testing.assert_close(post.sum(), torch.tensor(1.))

    def test_no_lookahead_and_no_action_reuse(self):
        visible, _ = world.scenes(1, 1070)
        first = lab.first_plan(visible)
        trials = []
        for last in (108, 0):
            observations = iter((176, 142, last))
            calls = []

            def observe(action):
                calls.append(int(action[0]))
                return torch.tensor([next(observations)])

            rows = lab.investigate(visible, first, observe, demo=True)
            self.assertEqual(len(set(calls)), 3)
            self.assertNotIn(0, calls)
            trials.append(rows)
        for t in (0, 1, 2):
            a, b = (trial[t] for trial in trials)
            self.assertEqual(a["prediction"], b["prediction"])
            self.assertEqual(a["action"], b["action"])
            self.assertEqual(a["branches"], b["branches"])
            if t < 2:
                torch.testing.assert_close(a["belief"], b["belief"])
        self.assertNotEqual(a["verified"], b["verified"])

    def test_late_expansion_does_not_depend_on_other_balls(self):
        # 8 号只在末轮扩展，1070 号第二轮已经生成了八条精细候选。
        views = [world.scenes(1, s)[0] for s in (8, 1070)]

        def run(n):
            v = (torch.cat([z[0] for z in views[:n]]), views[0][1], torch.cat([z[2] for z in views[:n]]))
            stream = iter(([86, 176], [69, 142], [61, 108]))
            return lab.investigate(v, lab.first_plan(v), lambda a: torch.tensor(next(stream)[:n]))

        for a, b in zip(run(1), run(2), strict=True):
            for key in ("action", "oldFit", "fit", "belief", "abstain"):
                torch.testing.assert_close(a[key][0], b[key][0], rtol=1e-4, atol=1e-5)

    def test_wind_and_unsupported_event(self):
        wind, locked = (lab.run_experiment(s) for s in (8, 2))
        self.assertEqual((wind["truth"], locked["truth"]), (3, 4))
        self.assertFalse(wind["rounds"][1]["expanded"])
        last = wind["rounds"][-1]
        self.assertTrue(last["alarm"] and not last["abstain"])
        self.assertGreater(last["belief"][3], .9)
        self.assertTrue(locked["rounds"][-1]["abstain"])
        self.assertGreater(max(locked["rounds"][-1]["old"]), .99)
        for row in locked["rounds"]:
            self.assertEqual(row["actual"][4:9], [row["actual"][3]] * 5)

    def test_calibration_and_rejection_scoring(self):
        # 锁定不在四类中，即使系统正确拒答，也不能把最高票当作猜对。
        y = torch.tensor([0, 0, 4, 4])
        guess = torch.zeros(4, 3, dtype=torch.long)
        d = dict(raw=torch.full((4, 3), .99), truth=y, guess=guess)
        table = lab.calibrate(d)
        self.assertEqual(table[-1]["n"][-1], 4)
        self.assertEqual(table[-1]["rate"][-1], .5)
        r = lab.calibration_report(d, table[-1])
        self.assertAlmostEqual(r["after"], 0.)
        self.assertAlmostEqual(r["brierAfter"], .25)
        self.assertGreater(r["before"], .48)
        d.update(one=guess[:, 0], fixed=guess[:, 0], random=guess[:, 0], active=torch.tensor([0, -1, -1, 1]),
                 alarm=torch.ones(4, dtype=torch.bool))
        active = lab.report(d, table, 4)["methods"]["active"]
        self.assertEqual([active[k] for k in ("accuracy", "coverage", "acceptedAcc", "reject")], [.5] * 4)


if __name__ == "__main__":
    unittest.main()
