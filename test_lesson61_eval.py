"""从第61课实录核对前三、配对改选、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson61 as lab
import lesson61_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.model = job.load_model()
        cls.batches = [(b, {k: torch.tensor(v) for k, v in b["stats"][4]["audit"].items()})
                       for b in (cls.d, cls.d["confirm"])]

    def test_separated_seeds_and_baseline(self):
        groups = [self.d[k] for k in ("seeds", "trainSeeds", "calibrationSeeds", "oldSeeds")]
        groups += [self.d["confirm"]["seeds"], job.HISTORY]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(self.model["cut"], self.d["cut"])
        self.assertEqual(self.model["samples"], 1536)
        self.assertEqual(self.model["validation"], 768)
        self.assertEqual(len(self.model["reviewers"]), 5)
        self.assertEqual(self.d["calibration"], self.model["calibration"])
        prior = json.loads(job.last.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 8]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :3]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r)
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(self.d["legacy"]["rows"][2]["loss45"], 69)
        h = history["diagnosis"]
        self.assertEqual([h[k] for k in ("available", "covered", "first", "second", "third", "missed")],
                         [177, 139, 93, 23, 23, 46])

    def test_locked_trio(self):
        for b, d in self.batches:
            self.assertTrue(torch.equal(d["top3"], d["order"][:, 2, :3]))
            trio = d["order"][:, 2:, :3].sort(dim=2).values
            self.assertTrue((trio == trio[:, :1]).all())
            self.assertTrue((d["order"][:, 3:, 3:] == d["order"][:, 2:3, 3:]).all())
            torch.testing.assert_close(d["net"], d["gain"]-d["loss"])
            self.assertTrue((d["loss"]+d["gain"] <= 1.00001).all())
            best, index = d["net"].max(1)
            for policy, cut in ((7, 0.), (8, self.d["cut"])):
                j = torch.where(best > cut, index+1, 0)
                self.assertTrue(torch.equal(d["top3"].gather(1, j[:, None])[:, 0], d["choice"][:, policy]))
            stress = d["stress"]
            # 浮点累加 0.85 与 0.15 的加权奖励，理论满分可能高出一个 float32 间隔。
            self.assertTrue(((stress >= 0) & (stress <= 1+torch.finfo(stress.dtype).eps)).all())
            ratios = d["trialRatios"]
            self.assertTrue(((ratios >= .35) & (ratios <= .70)).all())
            official = d["fault"] == 1
            a = d["four_strict"][official, 1]
            won = a.gather(1, d["choice"][official])
            self.assertEqual(int(a.gather(1, d["top3"][official]).any(1).sum()), b["diagnosis"]["covered"])
            for i, info in enumerate(b["diagnosis"]["routes"]):
                self.assertEqual(info["saved"], int((won[:, i] & ~won[:, 2]).sum()))
                self.assertEqual(info["spoiled"], int((~won[:, i] & won[:, 2]).sum()))
                self.assertEqual(info["net"], int(won[:, i].sum()-won[:, 2].sum()))
                self.assertEqual(info["picked"], b["stats"][4]["rows"][i]["byFault"][0]["strict"])

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["first"]+row["more"]+row["infer"])
            self.assertGreater(min(row[k] for k in ("first", "more", "infer")), 0)
        self.assertGreater(clock["train"], 0)

    def test_grading_and_budget(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            for k, v in job.diagnose(d).items():
                self.assertEqual(b[k], v)
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertTrue(torch.equal(d["fault"], torch.cat([disturbance(job.N, s)[0] for s in b["seeds"]])))
            for k in ("strict", "hit"):
                full = d["four_"+k]
                pair = torch.stack([full[:, 0], full[torch.arange(len(full)), d["fault"]]], 1)
                self.assertTrue(torch.equal(pair, d["all_"+k]))
                self.assertTrue(torch.equal(pair.gather(2, d["choice"][:, None].expand(-1, 2, -1)), d[k]))
            order = d["order"]
            scores = d["scores"].gather(2, order)
            self.assertTrue((scores.diff(dim=2) <= 0).all())
            self.assertTrue((order.sort(2).values == torch.arange(9)).all())
            self.assertTrue(torch.equal(d["choice"], order[:, :, 0]))
            self.assertTrue((d["choice"] < d["counts"]).all())
            moves = d["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_lesson_replay(self):
        d = self.d
        params = {k: d[k] for k in ("seed", "world", "goal", "fault")}
        self.assertEqual(control_fields(list(params.items()), with_fault=True), params)
        with self.assertRaises(ValueError):
            control_fields(list(params.items())+[("ratio", .5)], with_fault=True)
        _, ratio, angle = disturbance(1, d["seed"], d["fault"])
        for play in d["plays"]:
            self.assertEqual(play["frames"], 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            plan = play["plan"]
            self.assertEqual(plan["choice"], plan["order"][0])
            c = plan["choices"][plan["choice"]]
            self.assertEqual(c["passed"][d["fault"]], play["strict"])
            self.assertEqual(c["scored"][d["fault"]], play["hit"])
            self.assertEqual(c["at"], play["steps"][1]["at"])
            actual = disturb(torch.tensor([c["action"]]), ratio, angle)
            torch.testing.assert_close(actual[0], torch.tensor(play["steps"][1]["action"]))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_new_fault_cannot_affect_plans(self):
        d = self.d
        other = lab.interactive(d["seed"], d["world"], d["goal"], (d["fault"]+1) % 4)
        self.assertEqual(other["backend"], "OpenCL")
        for p, q in zip(d["plays"], other["plays"], strict=True):
            for k in ("choice", "order", "test", "top3", "trialRatios", "stress", "gain", "loss", "net", "cut"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
