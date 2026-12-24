"""第51课。复核动作时序、盲选、三组干扰、独立回放与新增的 GPU 路径。"""
from contextlib import closing
import json
import os
import unittest

import torch

import lesson51_eval as job
import lesson51_plan as plan
from lesson36_world import limit
from lesson40_world import exam
from lesson50_world import disturb, disturbance
from lesson51_report import summary
from server import control_fields


def audit(g):
    return {k: torch.tensor(v) for k, v in g["audit"].items()}


class Recoverability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(job.REPORT.read_text("utf8"))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_holdout_and_replay(self):
        d = self.data
        sets = (job.OLD, *d["priorSeeds"], d["calibrationSeeds"], d["seeds"], d["confirm"]["seeds"])
        self.assertEqual(len(set().union(*sets)), sum(map(len, sets)))
        for g in (d["legacy"], *d["prior"]):
            self.assertEqual(summary(4, audit(g))["rows"], g["rows"])
        self.assertEqual(d["legacy"]["rows"][0]["loss45"], 32)
        for g in d["prior"]:
            self.assertEqual(g["rows"][0]["byFault"][0]["strict"], 37)
            self.assertEqual(g["rows"][0]["byFault"][0]["n"], 128)

    def test_rebuild_and_isolation(self):
        for batch in (self.data, self.data["confirm"]):
            pause = audit(batch["stats"][4])
            for i, g in enumerate(batch["stats"]+[batch["twin"]]):
                d = audit(g)
                self.assertEqual(summary(i, d)["rows"], g["rows"])
                self.assertTrue(torch.equal(d["fault"], pause["fault"]))
                self.assertTrue(torch.equal(d["opens"], pause["opens"]))
                self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
                self.assertFalse((d["generated"][:, -1] & ~d["weak"][:, -1]).any())
                not_used = d["choice"][:, -1] != 2
                for k in ("strict", "hit", "kind"):
                    self.assertTrue(torch.equal(d[k][not_used, :, -1], d[k][not_used, :, -2]))
                    failed = d[k][d["fault"] == 2, 1, 1:].reshape(-1, 2, 3)
                    self.assertTrue((failed == failed[:, :, :1]).all())

    def test_thresholds_and_budget(self):
        for batch in (self.data, self.data["confirm"]):
            g = batch["stats"][4]
            d = audit(g)
            x = {k: torch.tensor(v) for k, v in g["decisions"].items()}
            risk = x.pop("projected")
            x["projected"] = risk[:, None]
            job.validate(dict(**d, **x))
            cap = risk[:, :2]
            self.assertTrue(torch.equal(x["starts"][:, 0], x["starts"][:, 2]))
            self.assertTrue(torch.equal(x["starts"][:, 3], x["starts"][:, 5]))
            self.assertTrue(torch.equal(cap[:, 0, 2], cap[:, 1, 2]))
            self.assertEqual(self.data["margin"], job.MARGIN)
            self.assertEqual(self.data["threshold"], job.THRESHOLD)

    def test_both_counterfactuals(self):
        for batch in (self.data, self.data["confirm"]):
            g = batch["stats"][4]
            d = audit(g)
            c = batch["comparison"]
            twin = {k: torch.tensor(v) for k, v in c.items() if k != "rows"}
            self.assertEqual(job.counterfactual(d, twin), c)
            ids, owner = torch.arange(g["n"]), d["choice"][:, -2]
            for k in ("strict", "hit"):
                self.assertTrue(torch.equal(twin[k][ids, :, owner], d[k][:, :, -2]))
            for r in c["rows"]:
                self.assertEqual(r["used"], r["unique"]+r["lost"]+r["ties"]+r["stuck"])
            self.assertEqual(c["rows"][3]["unique"]+c["rows"][3]["lost"], 0)

    def test_single_scene(self):
        d = self.data
        fault, ratio, angle = disturbance(1, d["seed"], d["fault"])
        self.assertEqual(fault.item(), 1)
        self.assertEqual(len(d["plays"]), 7)
        for i, play in enumerate(d["plays"]):
            steps = play["steps"]
            self.assertEqual([r["decided"] for r in steps], [0, 16, 48])
            self.assertEqual(len(play["path"]), 80)
            self.assertEqual(play["frames"], 80)
            u = torch.tensor([play["feedback"]["planned"]])
            torch.testing.assert_close(disturb(u, ratio, angle)[0], torch.tensor(steps[1]["action"]))
            if not i:
                continue
            p = play["plan"]
            candidate = p["choices"][p["choice"]]
            self.assertEqual(candidate["at"], steps[1]["at"])
            self.assertEqual(candidate["action"], play["feedback"]["planned"])
            self.assertAlmostEqual(candidate["score"], max(r["score"] for r in p["choices"]))
        self.assertFalse(d["plays"][-2]["strict"])
        self.assertTrue(d["plays"][-1]["strict"])
        self.assertEqual(d["plays"][-1]["plan"]["choice"], 2)

    def test_api(self):
        common = [("seed", 4), ("goal", [11, 22]), ("world", 4)]
        for f in (0, 1, 2, 3):
            self.assertEqual(control_fields(common+[("fault", f)], with_fault=True)["fault"], f)
        for bad in (True, -1, 4, 2.1):
            with self.assertRaises(ValueError):
                control_fields(common+[("fault", bad)], with_fault=True)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_independent_clock_gpu(self):
        (p, v, goal), _ = exam(5, 51001, 4)
        packed = plan.hypotheses(None, None, len(p), 12)
        rng = torch.Generator().manual_seed(510)
        actions = limit(torch.randn(5, 47, 2, generator=rng))
        times = torch.randint(17, (5, 47), generator=rng)
        with closing(job.GPU()) as gpu:
            for start in (0, 16, 48):
                args = p, v, goal, packed, actions, times if start else times*0, start
                a, b = plan.forecast(*args, None), plan.forecast(*args, gpu)
                torch.testing.assert_close(a, b, atol=3e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
