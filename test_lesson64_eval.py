"""从第64课实录核对配对限幅、置信放行、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson64 as lab
import lesson64_eval as job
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
        groups = [self.d[k] for k in ("seeds", "scaleSeeds", "trainSeeds", "calibrationSeeds", "oldSeeds")]
        groups += [self.d["confirm"]["seeds"], job.HISTORY]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(list(map(len, self.model["heads"])), [5, 5, 5])
        self.assertEqual(self.d["calibration"], self.model["calibration"])
        prior = json.loads(job.prior.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 7, 8, 9]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :5]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r)
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(history["errors"], {"lost": 18, "wrong": 15})

    def test_teacher(self):
        from lesson64_value import inventory
        d = {k: torch.tensor(v) for k, v in self.model["evidence"].items()}
        self.assertEqual(d["real"].shape, (768, 6, 4))
        self.assertEqual(inventory(d), self.d["training"])
        prev = json.loads(job.joint.REPORT.read_text("utf8"))
        original = torch.cat([torch.tensor(b["stats"][4]["audit"]["four_strict"])[:, 1]
                              for b in (prev, prev["confirm"])])
        self.assertTrue(torch.equal(original.gather(1, d["routes"]), d["real"][:, :, 0]))
        for s, block in zip(job.TRAIN, d["ratios"].split(job.N), strict=True):
            rng = torch.Generator().manual_seed(64000000+s)
            self.assertTrue(torch.equal(block[:, 0], disturbance(job.N, s, 1)[1]))
            self.assertTrue(torch.equal(block[:, 1:], .35+.35*torch.rand(job.N, 3, generator=rng)))

    def test_range_and_protection(self):
        from lesson64_value import confidence
        guard = self.model["calibration"]
        self.assertLessEqual(20*guard["lost"], guard["wins"])
        for b, d in self.batches:
            c, top = d["choice"], d["top5"]
            routes = torch.cat([torch.zeros_like(top[:, :1]), top], 1)
            self.assertTrue(torch.equal(routes.gather(1, d["nets"].argmax(2)), c[:, 5:9]))
            self.assertTrue(torch.equal(c[:, 8], d["proposal"]))
            x = torch.stack([d["votes"], d["nets"][:, -1].amax(1), d["spread"]], 1)
            p = confidence(guard["mapping"], d["proposal"], x)
            torch.testing.assert_close(p, d["confidence"])
            self.assertTrue(torch.equal(d["accepted"], p > guard["cut"]))
            self.assertTrue(torch.equal(c[:, 10], torch.where(d["accepted"], c[:, 8], 0)))
            self.assertTrue(torch.equal(c[:, 9], torch.where(d["randomAccept"], c[:, 8], 0)))
            self.assertFalse((d["randomAccept"] & (c[:, 8] == 0)).any())
            self.assertTrue(torch.equal(d["accepted"].view(-1, 128).sum(1), d["randomAccept"].view(-1, 128).sum(1)))
            self.assertEqual(d["stress"].shape, (384, 6, 8))
            self.assertEqual(d["trialRatios"].shape, (384, 8))

    def test_change_by_stage(self):
        for b, d in self.batches:
            diag = b["diagnosis"]
            mask = d["fault"] == 1
            won = d["four_strict"][:, 1].gather(1, d["choice"])[mask]
            for k, i, j in (("key", 5, 6), ("labels", 6, 7), ("repeat", 7, 8), ("gate", 8, 10),
                            ("matched", 9, 10), ("vsBase", 7, 10), ("vsPrior", 4, 10)):
                self.assertEqual(diag[k]["saved"], int((~won[:, i] & won[:, j]).sum()))
                self.assertEqual(diag[k]["spoiled"], int((won[:, i] & ~won[:, j]).sum()))
            for i, info in enumerate(diag["routes"]):
                self.assertEqual(info["saved"], int((won[:, i] & ~won[:, 0]).sum()))
                self.assertEqual(info["spoiled"], int((~won[:, i] & won[:, 0]).sum()))
                self.assertEqual(info["picked"], b["stats"][4]["rows"][i]["byFault"][0]["strict"])
            flip = won[:, 8] != won[:, 0]
            self.assertEqual(int(flip.sum()), diag["reliability"]["flips"])
            for k in ("votes", "confidence"):
                error = (d[k][mask][flip]-won[flip, 8].float()).square()
                key = "voteBrier" if k == "votes" else "confidenceBrier"
                self.assertAlmostEqual(float(error.mean()), diag["reliability"][key])

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["gate"]+row["more"])
            self.assertGreater(min(row[k] for k in ("base", "gate", "more", "previous")), 0)
        self.assertGreater(clock["train"], 0)
        self.assertEqual(clock, job.timing(self.model, clock["batches"], self.d, self.d["confirm"]))
        full = clock["rates"][-1]
        self.assertEqual(full["net"], sum(r["net"] for r in clock["rates"][:2]))
        self.assertAlmostEqual(full["perSecond"], full["net"]/clock["total"])
        self.assertEqual(full["net"], full["repeatNet"]+full["gateNet"])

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
            for k in ("choice", "order", "test", "top5", "trialRatios", "stress", "nets", "votes", "spread",
                      "confidence", "cut", "accepted", "proposal", "randomAccept"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
