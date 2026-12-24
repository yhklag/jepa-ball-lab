"""从第63课实录核对加测收益、分条件保护、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson63 as lab
import lesson63_eval as job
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
        self.assertEqual(self.model["samples"], 1152)
        for key, n in (("labels", 1152), ("validation", 384)):
            self.assertEqual(sum(self.model[key][k] for k in ("won", "lost", "tied")), n)
        self.assertEqual(len(self.model["gates"]), 5)
        self.assertEqual(len(self.model["heads"]), 5)
        self.assertEqual(self.d["calibration"], self.model["calibration"])
        prior = json.loads(job.prior.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 2, 9, 4, 5]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :6]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r)
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(self.d["legacy"]["rows"][2]["loss45"], 69)
        self.assertEqual(history["prior"], {"switched": 96, "saved": 5, "spoiled": 14})

    def test_range_and_protection(self):
        from lesson63_value import utility
        guard = self.model["calibration"]
        self.assertLessEqual(20*guard["lost"], guard["wins"])
        self.assertLess(guard["cuts"][0], guard["cuts"][1])
        for b, d in self.batches:
            c, top, expanded = d["choice"], d["top5"], d["expand"]
            self.assertTrue(torch.equal(top, d["order"][:, 2, :5]))
            self.assertTrue(torch.equal(expanded, d["voi"] > 0))
            self.assertTrue(torch.equal(c[:, 7], torch.where(expanded, c[:, 5], c[:, 4])))
            # 每个种子依次抽六组排列。公开的停顿题是第五组，前四组的名额不会改变排列。
            draws = []
            for block, seed in zip(expanded.split(job.N), b["seeds"], strict=True):
                rng = torch.Generator().manual_seed(630000+seed)
                for _ in range(5):
                    order = torch.randperm(job.N, generator=rng)
                picked = torch.zeros_like(block)
                picked[order[:int(block.sum())]] = True
                draws.append(picked)
            random = torch.cat(draws)
            self.assertTrue(torch.equal(d["randomExpand"], random))
            self.assertTrue(torch.equal(c[:, 6], torch.where(random, c[:, 5], c[:, 4])))
            self.assertTrue(torch.equal(c[:, 8], d["proposal"]))
            cut = torch.tensor(guard["cuts"])[(d["risk"] > guard["riskCut"]).long()]
            self.assertTrue(torch.equal(d["cut"], cut))
            self.assertTrue(torch.equal(c[:, 9], torch.where(d["edge"] > cut, c[:, 8], 0)))
            self.assertTrue(torch.equal(d["uniform"], torch.where(d["edge"] > guard["uniform"], c[:, 8], 0)))
            score = utility(d["values"])
            score[~expanded, 3:5] = -torch.inf
            chosen = top.gather(1, score[:, :5].argmax(1, keepdim=True))[:, 0]
            self.assertTrue(torch.equal(c[:, 8], chosen))

    def test_change_by_stage(self):
        for b, d in self.batches:
            diag = b["diagnosis"]
            cap = d["four_strict"][:, 1]
            truth = cap.gather(1, d["top5"])
            mask = d["fault"] == 1
            outcome = cap.gather(1, d["choice"])[mask]
            for k, i, j in (("search", 4, 7), ("decision", 7, 8), ("safety", 8, 9), ("vsFixed", 4, 9)):
                self.assertEqual(diag[k]["saved"], int((~outcome[:, i] & outcome[:, j]).sum()))
                self.assertEqual(diag[k]["spoiled"], int((outcome[:, i] & ~outcome[:, j]).sum()))
            official = d["fault"] == 1
            won = cap.gather(1, d["choice"])[official]
            covered = truth[official, :3].any(1)
            self.assertEqual(int(covered.sum()), diag["covered"])
            self.assertEqual(int(truth[official].any(1).sum()), diag["five"])
            self.assertEqual(int((covered | (d["expand"][official] & truth[official].any(1))).sum()),
                             diag["adaptive"])
            for i, info in enumerate(diag["routes"]):
                self.assertEqual(info["rescued"]+info["wrong"]+info["refused"], diag["missed"])
                self.assertEqual(info["rescued"]+info["extra"], info["saved"])
                self.assertEqual(info["saved"], int((won[:, i] & ~won[:, 2]).sum()))
                self.assertEqual(info["spoiled"], int((~won[:, i] & won[:, 2]).sum()))
                self.assertEqual(info["picked"], b["stats"][4]["rows"][i]["byFault"][0]["strict"])

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["gate"]+row["more"]+row["infer"]+row["protect"])
            self.assertGreater(min(row[k] for k in ("base", "gate", "more", "infer", "control")), 0)
        self.assertGreater(clock["train"], 0)
        self.assertEqual(clock, job.timing(self.model, clock["batches"], self.d, self.d["confirm"]))
        full = clock["rates"][-1]
        self.assertEqual(full["net"], sum(r["net"] for r in clock["rates"][:2]))
        self.assertAlmostEqual(full["perSecond"], full["net"]/clock["total"])
        self.assertAlmostEqual(full["searchRate"], full["searchNet"]/(clock["gate"]+clock["more"]))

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
            for k in ("choice", "order", "test", "top5", "trialRatios", "stress", "voi", "values", "risk", "cut",
                      "uncertainty", "expand", "proposal", "edge"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
