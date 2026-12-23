"""第 38 课。日常检查用 CPU，显式开启后可逐批复核 GPU 推演。"""
import json
import math
import os
import unittest
from contextlib import closing

import torch

from lesson36_world import INTERVAL, LIMIT
from lesson37 import ACTORS, WEIGHTS, control, execute, interactive, load_models
from lesson38 import POLICIES, REPORT, play, run_experiment
from lesson38_eval import SETS, batch_exam, evaluate
from lesson38_sense import infer, observe
from lesson38_world import exam, move
from physics import render


class Lesson38(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = interactive()
        cls.report = json.loads(REPORT.read_text("utf8"))

    def test_same_judge_and_reference(self):
        (p, v, goal), wall = exam(128, 39601, 0, "cpu")
        old = control(self.models, (p, v, goal), 4, 2)
        rr = play(self.models, (p, v, goal), wall, 0)
        self.assertTrue(torch.equal(old["path"], rr["path"]))
        expected, velocity = execute(p, v, old["actions"][:, 0], 4, INTERVAL)
        actual, observed, _ = move(p, v+old["actions"][:, 0], wall)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(velocity, observed))

    def test_no_hidden_information(self):
        # 两个世界均在同一处反弹。即便远端长度不同，第二推也不能先知先觉。
        op, _ = exam(1, 1, 0, "cpu")
        p, v = op[:2]
        o = tuple(x.expand(2, -1) for x in (p, v, p.new_tensor([[6, 5]])))
        wall = p.new_tensor([[16, 6, 26], [16, 12, 20]])
        r = play(self.models, o, wall, 5)
        self.assertTrue(torch.equal(r["path"][0, :16], r["path"][1, :16]))
        self.assertTrue(r["estimates"][0]["known"].all())
        for key in ("walls", "action", "gain"):
            a, b = r["steps"][1][key]
            torch.testing.assert_close(a, b)

    def test_evidence(self):
        wall = torch.tensor([[15.3, 8., 25.]])
        def shot(y, x=8., vx=1.):
            start = torch.tensor([[x, y]])
            path, _, bounce = move(start, torch.tensor([[vx, 0.]]), wall)
            return observe(render(torch.cat([start[:, None], path], 1))), bool(bounce)
        hit, yes = shot(12.)
        passed, no = shot(6.)
        self.assertTrue(yes and not no)
        a = infer([hit])
        b = infer([hit, passed])
        self.assertAlmostEqual(float(b["walls"][0, 0, 0]), 15.3, delta=.05)
        self.assertTrue((b["walls"][..., 1] < 12.1).all())
        self.assertTrue((b["walls"][..., 1] > 5.8).all())
        self.assertLess(float(b["width"][0]), float(a["width"][0]))
        self.assertFalse(infer([passed])["known"].any())
        outer, _ = shot(12., 7., -.7)
        self.assertFalse(outer["found"].any())

    def test_interactive(self):
        for c in [self.report, *self.report["cases"]]:
            z = run_experiment(c["seed"], c["world"], c["goal"])
            if c is self.report:
                for key in z:
                    self.assertEqual(z[key], c[key])
            for r in z["plays"]:
                self.assertEqual(len(r["actions"]), (r["frames"]-1)//16+1)
                self.assertEqual(len(r["steps"]), len(r["actions"]))
                self.assertLessEqual(r["frames"], 48)
                self.assertEqual(r["frames"], len(r["path"]))
                self.assertTrue(all(math.hypot(*a) <= LIMIT+1e-5 for a in r["actions"]))
                self.assertEqual(r["actions"][0], z["plays"][0]["actions"][0])
                self.assertTrue(all(0 <= s["gain"] <= 1.00001 for s in r["steps"]))
                self.assertTrue(all(not s["probe"] or s["at"] == 16 for s in r["steps"]))
                self.assertEqual(r["hit"], all(math.dist(p, c["goal"]) <= 3 for p in r["path"][-3:]))

    def test_report(self):
        for s in self.report["stats"]:
            rows = s["rows"]+[s["singleTwo"]]
            for i, r in enumerate(rows):
                self.assertEqual(r["hits"], sum(b["hits"][i] for b in s["batches"]))
                self.assertAlmostEqual(r["rate"], r["hits"]/s["n"])
                self.assertTrue(1 <= r["pushes"] <= 3)
            for p in s["pairs"]:
                self.assertEqual(rows[p["new"]]["hits"]-rows[p["base"]]["hits"], p["saved"]-p["lost"])
            self.assertEqual(len(s["rows"]), len(POLICIES))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD OpenCL 复核")
    def test_gpu(self):
        from lesson38_opencl import Planner
        with closing(Planner()) as gpu:
            op, wall = exam(32, 38901, 1, "cpu")
            for policy in range(1, 7):
                a = play(self.models, op, wall, policy, gpu)
                b = play(self.models, op, wall, policy)
                torch.testing.assert_close(a["path"], b["path"])
            actual = evaluate(gpu)
        for a, b in zip(actual["stats"], self.report["stats"], strict=True):
            self.assertEqual(a["batches"], b["batches"])
            self.assertEqual(a["pairs"], b["pairs"])

    @unittest.skipUnless(os.getenv("JEPA_TEST_38_REFERENCE") == "1", "显式开启全量 PyTorch 独立复核")
    def test_full_reference(self):
        weights = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["weights"]
        actors = torch.load(ACTORS, weights_only=True, map_location="cpu")
        for i, (group, team) in enumerate(zip(weights, actors, strict=True)):
            models = load_models(group, team, "cpu")
            for j, (_, base, w) in enumerate(SETS):
                rr = batch_exam(models, base+i, w, "cpu")
                hits = [int(r["hit"].sum()) for r in rr]
                self.assertEqual(hits, self.report["stats"][j]["batches"][i]["hits"])


if __name__ == "__main__":
    unittest.main()
