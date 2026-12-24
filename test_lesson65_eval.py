"""从第65课实录核对名单、价值分解、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson65 as lab
import lesson65_eval as job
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
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 8, 10]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :4]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r)
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(history["diagnosis"]["lost"], 57)
        self.assertEqual(history["diagnosis"]["fixedFound"], 46)
        self.assertEqual(history["diagnosis"]["missedWithoutProposal"], 24)

    def test_training_pairs(self):
        previous = job.prior.load_model()
        y = torch.tensor(previous["evidence"]["real"])
        labels = self.d["training"]
        self.assertEqual(labels["pairs"], previous["training"]["comparisons"])
        self.assertEqual(labels["flips"], int((y[:, 1:] != y[:, :1]).sum()))
        self.assertEqual(labels["wins"], int((y[:, 1:] & ~y[:, :1]).sum()))
        self.assertEqual(labels["rounds"], y.shape[2])
        self.assertEqual(labels["openings"], y.shape[0])

    def test_rank_and_guard(self):
        guard = self.d["calibration"]
        self.assertLessEqual(20*guard["lost"], guard["wins"])
        for b, d in self.batches:
            c, top = d["choice"], d["top5"]
            p, q = d["flip"], d["win"]
            self.assertTrue(((p >= 0) & (p <= 1) & (q >= 0) & (q <= 1)).all())
            torch.testing.assert_close(d["net"], p*(2*q-1))
            score = d["net"]-guard["penalty"]*d["risk"]-guard["fee"]
            score[:, 0] = 0
            torch.testing.assert_close(d["utility"], score)
            old = d["prior"].gather(1, top).masked_fill(top == 0, -torch.inf)
            first = top.gather(1, old.argsort(dim=1, descending=True, stable=True)[:, :3])
            self.assertTrue(torch.equal(first, d["fixed"]))
            self.assertTrue(torch.equal(c[:, 2], d["proposal"]))
            for i, key, score in ((4, "fixed", "direct"), (5, "diverse", "direct"),
                                  (6, "fixed", "net"), (7, "diverse", "net"),
                                  (8, "fixed", "utility"), (9, "fixed", "utility"), (10, "diverse", "utility")):
                menu = d[key][:, :1 if i == 8 else 3]
                best, pos = d[score].gather(1, menu).max(1)
                predicted = torch.where(best > 0, menu[torch.arange(len(menu)), pos], 0)
                self.assertTrue(torch.equal(predicted, c[:, i]))
            self.assertEqual(d["stress"].shape, (384, 6, 8))
            self.assertEqual(d["trialRatios"].shape, (384, 8))

    def test_coverage_and_switching(self):
        for b, d in self.batches+[(self.d["history"], {k: torch.tensor(v) for k, v in self.d["history"]["audit"].items()})]:
            diag = b["diagnosis"]
            mask = d["fault"] == 1
            cap = d["four_strict"][:, 1]
            won = cap.gather(1, d["choice"])[mask]
            self.assertEqual(diag["binary"], int((won[:, 0] | won[:, 2]).sum()))
            for k in ("fixed", "diverse"):
                solved = cap.gather(1, d[k])[mask].any(1) | won[:, 0]
                self.assertEqual(diag[k], int(solved.sum()))
            missed = diag["missed"]
            self.assertEqual(diag["lost"], diag["recovered"]+sum(missed[k] for k in
                             ("omitted", "notPositive", "vetoed", "other")))
            self.assertLessEqual(missed["vetoedWinner"], missed["vetoed"])
            for k, i, j in (("directMenu", 4, 5), ("splitFixed", 4, 6), ("splitDiverse", 5, 7),
                            ("splitMenu", 6, 7), ("guard", 7, 10), ("switching", 8, 10),
                            ("guardMenu", 9, 10), ("vsPrior", 3, 10)):
                self.assertEqual(diag[k]["saved"], int((~won[:, i] & won[:, j]).sum()))
                self.assertEqual(diag[k]["spoiled"], int((won[:, i] & ~won[:, j]).sum()))
            for key in ("saved", "spoiled", "switched"):
                self.assertEqual(sum(r[key] for r in diag["backups"]), diag["switching"][key])
            p = diag["probability"]
            self.assertEqual(p["n"], 3*diag["n"])
            self.assertLessEqual(p["wins"], p["flips"])

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["menu"]+row["infer"]+row["guard"]-row["oldGate"])
            self.assertGreater(min(row[k] for k in ("base", "menu", "infer", "guard", "oldGate")), 0)
        self.assertGreater(clock["train"], 0)
        self.assertEqual(clock, job.timing(self.model, clock["batches"], self.d, self.d["confirm"]))
        full = clock["rates"][-1]
        self.assertEqual(full["net"], sum(r["net"] for r in clock["rates"][:2]))
        self.assertAlmostEqual(full["perSecond"], full["net"]/clock["total"])
        self.assertEqual(full["net"], sum(b["diagnosis"]["routes"][10]["picked"]-
                                          b["diagnosis"]["routes"][3]["picked"] for b, _ in self.batches))
        for row in clock["batches"]:
            self.assertEqual(row["total"], sorted(r["total"] for r in row["repeats"])[1])

    def test_grading_and_budget(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            rows = b["stats"][4]["rows"]
            self.assertEqual(rows[0]["byFault"][0]["top"][1:], [None, None])
            self.assertIsNone(rows[8]["byFault"][0]["top"][2])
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
            for k in ("choice", "order", "test", "top5", "trialRatios", "stress", "fixed", "diverse", "proposal",
                      "net", "win", "direct", "flip", "risk", "utility", "prior", "penalty", "fee"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
