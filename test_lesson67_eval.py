"""从第67课实录核对机会、重搜、唯一赢家、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson67 as lab
import lesson67_eval as job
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
        self.assertEqual(len(self.model["heads"]), 5)
        self.assertEqual(self.d["calibration"], self.model["calibration"])
        prior = json.loads(job.prior.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 8]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :3]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r, self.model["baseChance"])
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        diag = history["diagnosis"]
        self.assertEqual((diag["possible"], diag["single"], diag["extra"]), (75, 58, 25))
        self.assertEqual(diag["routes"][2]["inside"], 1)

    def test_training_totals(self):
        records = self.d["training"]
        self.assertEqual(records["event"]["n"], job.N*len(job.TRAIN))
        keep, inside, extra, dead = records["event"]["positive"]
        self.assertEqual(keep+inside+extra+dead, records["event"]["n"])
        self.assertAlmostEqual(inside/records["event"]["n"], self.d["baseChance"])
        self.assertLessEqual(records["solo"]["n"], records["win"]["n"])
        guard = self.d["calibration"]
        self.assertLessEqual(20*guard["lost"], guard["wins"])

    def test_choice_and_scope(self):
        rule = self.d["calibration"]
        for _, d in self.batches:
            c = d["choice"]
            probs = torch.stack([d[k] for k in ("keep", "chance", "outside", "dead")], 1)
            self.assertTrue((probs >= 0).all())
            torch.testing.assert_close(probs.sum(1), torch.ones(len(c)))
            torch.testing.assert_close(d["priority"], d["outside"]*(1-d["chance"]))
            opened = d["priority"] > rule["openCut"]
            self.assertTrue(torch.equal(opened, d["reopen"]))
            valid = d["valid"][:, None] > torch.arange(9)
            self.assertTrue((d["fullStress"][~valid] == 0).all())
            allowed = valid.clone()
            allowed[:, 0] = False
            menu = torch.zeros_like(allowed).scatter_(1, d["diverse"], True)
            mask = torch.where(opened[:, None], allowed, menu)
            chance = d["chance"]+opened*d["outside"]
            win = torch.where(opened[:, None], d["fullWin"], d["localWin"])
            solo = torch.where(opened[:, None], d["fullSolo"], d["localSolo"])
            net = chance[:, None]*(win+solo)/2-d["keep"][:, None]*d["harm"]-rule["penalty"]*d["risk"]-rule["fee"]
            torch.testing.assert_close(net.masked_fill(~mask, 0.), d["value"])
            gate = chance > rule["chanceCut"]
            for i, (scores, use, space) in enumerate((
                (d["localWin"], d["fail"] > rule["riskCut"], menu),
                (d["localWin"], d["chance"] > rule["chanceCut"], menu),
                (d["fullWin"], (d["chance"]+d["outside"]) > rule["chanceCut"], allowed),
                (win, gate, mask), (win+solo, gate, mask),
                (net, gate & (d["value"].amax(1) > 0), mask),
            ), 3):
                ids = scores.masked_fill(~space, -torch.inf).argmax(1)
                self.assertTrue(torch.equal(torch.where(use, ids, 0), c[:, i]), i)
                in_scope = space.clone()
                in_scope[:, 0] = True
                self.assertTrue(in_scope.gather(1, d["order"][:, i, :3]).all())
            self.assertEqual(d["fullStress"].shape, (384, 9, 8))

    def test_opportunities_and_unique_route(self):
        history = self.d["history"]
        for b, d in self.batches+[(history, {k: torch.tensor(v) for k, v in history["audit"].items()})]:
            a = b["diagnosis"]
            cap = d["four_strict"][:, 1]
            mask = d["fault"] == 1
            possible = mask & ~cap[:, 0]
            count = cap.gather(1, d["diverse"]).sum(1)
            full = (cap & (torch.arange(9) < d["valid"][:, None])).sum(1)
            extra = possible & (count == 0) & (full > 0)
            self.assertEqual(a["extra"], int(extra.sum()))
            self.assertEqual(a["found"], int((extra & d["reopen"]).sum()))
            self.assertEqual(a["single"], int((possible & (count == 1)).sum()))
            self.assertEqual(a["fullSingle"], int((possible & (full == 1)).sum()))
            self.assertEqual(a["selectedSingle"], int((possible & (torch.where(d["reopen"], full, count) == 1)).sum()))
            self.assertEqual(a["available"], a["first"]+a["possible"]+a["extra"])
            self.assertEqual(a["found"], sum(a[k] for k in ("outsideBelow", "outsideVeto", "outsideWrong", "added")))
            self.assertEqual(a["possible"]+a["extra"], a["routes"][8]["saved"]+
                             sum(a["missed"][k] for k in ("closed", "below", "veto", "wrong")))
            for i, route in enumerate(a["routes"]):
                j = d["choice"][:, i]
                saved = possible & cap[torch.arange(len(mask)), j]
                original = (d["diverse"] == j[:, None]).any(1)
                self.assertEqual(route["sole"], int((saved & original & (count == 1)).sum()))
                self.assertEqual(route["inside"]+route["extra"], int(saved.sum()))
                self.assertEqual(route["changed"], sum(route[k] for k in ("onWin", "onDead", "onExtra", "onPossible")))
                self.assertEqual(route["picked"], a["first"]+route["net"])
            self.assertEqual(a["matched"]["changed"], a["routes"][4]["changed"])
            self.assertEqual(a["routes"][6]["changed"], a["routes"][7]["changed"])

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["infer"]+row["search"]+row["guard"])
            self.assertGreater(min(row[k] for k in ("base", "infer", "search", "guard", "allMedian")), 0)
        self.assertGreater(clock["train"], 0)
        self.assertEqual(clock, job.timing(self.model, clock["batches"], self.d, self.d["confirm"]))
        full = clock["rates"][-1]
        self.assertEqual(full["net"], sum(r["net"] for r in clock["rates"][:2]))
        self.assertAlmostEqual(full["perSecond"], full["net"]/clock["total"])
        self.assertEqual(full["net"], sum(b["diagnosis"]["routes"][8]["picked"]-
                                          b["diagnosis"]["routes"][2]["picked"] for b, _ in self.batches))
        for row in clock["batches"]:
            self.assertEqual(row["allMedian"], sorted(r["allSearch"] for r in row["repeats"])[1])
            self.assertEqual(row["total"], sorted(r["total"] for r in row["repeats"])[1])

    def test_grading_and_budget(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            rows = b["stats"][4]["rows"]
            self.assertEqual(rows[0]["byFault"][0]["top"][1:], [None, None])
            self.assertIsNotNone(rows[8]["byFault"][0]["top"][2])
            for k, v in job.diagnose(d, self.model["baseChance"]).items():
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
            for k in ("choice", "order", "test", "penalty", "fee", "riskCut", "chanceCut", "openCut", *job.FIELDS[9:]):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
