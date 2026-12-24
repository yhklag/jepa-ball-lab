"""从第56课实录复算组间反例、边界判断、预算与封存排序。"""
import json
import os
import unittest

import torch

import lesson56 as lab
import lesson56_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.model = json.loads(job.NETWORK.read_text("utf8"))
        cls.batches = [(b, {k: torch.tensor(v) for k, v in b["stats"][4]["audit"].items()})
                       for b in (cls.d, cls.d["confirm"])]

    def test_separated_seeds_and_baseline(self):
        groups = [self.d[k] for k in ("seeds", "trainSeeds", "calibrationSeeds", "oldSeeds")]
        groups += [self.d["confirm"]["seeds"], job.HISTORY]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(self.model["calibrationCounts"], self.d["calibrationCounts"])
        self.assertEqual(self.model["margin"], self.d["margin"])
        self.assertEqual(self.model["samples"], 512)
        prior = json.loads(job.last.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 4, 6, 7]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :4]))
        history = self.d["history"]
        a = {k: torch.tensor(v) for k, v in history["audit"].items()}
        self.assertEqual(job.replay(prior, a)["rows"], history["rows"])
        self.assertEqual((history["outside"], history["refuted"], history["repaired"]), (3251, 267, 9))

    def test_four_cells_and_joint_scores(self):
        for batch, d in self.batches:
            f = d["four"]
            self.assertTrue(((f >= 0) & (f <= 1)).all())
            torch.testing.assert_close(f.sum(-1), torch.ones_like(d["joint"]))
            torch.testing.assert_close(f[..., 2]-f[..., 1], d["net"])
            torch.testing.assert_close(f[..., 0]+f[..., 2], d["joint"])
            torch.testing.assert_close(d["joint"][:, :1]+d["net"], d["joint"])
            self.assertEqual(job.consistency(d), batch["consistency"])
            self.assertEqual(batch["consistency"]["outside"], 0)

    def test_same_test_for_every_candidate(self):
        for batch, d in self.batches:
            n = torch.arange(len(d["choice"]))
            j = d["choice"][:, 1]
            torch.testing.assert_close(d["same"][n, j], d["own"][n, j])
            self.assertEqual(job.repair(d["choice"], d["all_strict"][:, 0], d["proof"]), batch["repair"])
            bad = d["all_strict"][n, 0, j] & ~d["proof"][n, j]
            for i, r in enumerate(batch["repair"]):
                candidate = d["choice"][:, i]
                repaired = bad & d["proof"][n, candidate]
                self.assertEqual(r["refuted"], int(bad.sum()))
                self.assertEqual(r["repaired"], int(repaired.sum()))
                self.assertEqual(r["retained"], int((repaired & d["all_strict"][n, 0, candidate]).sum()))
            self.assertEqual(batch["repair"][1]["repaired"], 0)

    def test_grading_and_eligibility(self):
        for batch, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], batch["stats"][4]["rows"])
            self.assertEqual(job.boundary(d, self.d["calibrationCounts"]), batch["boundary"])
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertTrue(torch.equal(d["fault"], torch.cat([disturbance(job.N, s)[0] for s in batch["seeds"]])))
            self.assertTrue(torch.equal(d["state"], d["boundary"].argmax(1)))
            y = d["four_strict"]
            self.assertTrue(torch.equal(y[:, 2], y[:, 2, :1].expand(-1, 9)))
            for k in ("strict", "hit"):
                full = d["four_"+k]
                pair = torch.stack([full[:, 0], full[torch.arange(len(y)), d["fault"]]], 1)
                self.assertTrue(torch.equal(pair, d["all_"+k]))
                self.assertTrue(torch.equal(pair.gather(2, d["choice"][:, None].expand(-1, 2, -1)), d[k]))
            score = d["scores"]
            self.assertTrue(torch.equal(score.argsort(dim=2, descending=True, stable=True), d["order"]))
            self.assertTrue(torch.equal(d["choice"], d["order"][:, :, 0]))
            self.assertTrue((d["counts"][:, :7] == 8).all())
            self.assertTrue((d["counts"][:, 8] == 9).all())
            for i in (7, 9):
                self.assertTrue(torch.equal(d["counts"][:, i] == 9, d["state"] == 2))
            self.assertTrue((d["choice"] < d["counts"]).all())
            for i, key in [(5, "own"), (6, "same")]:
                update = .22*d[key]+.10*torch.minimum(d[key], d["normal"])
                torch.testing.assert_close(score[:, i, :8], (score[:, 4]+update)[:, :8])
            torch.testing.assert_close(score[:, 6, :8], score[:, 7, :8])
            torch.testing.assert_close(score[:, 8, :8], score[:, 7, :8])
            protected = score[:, 7].clone()
            protected[:, 0] += self.model["margin"]
            torch.testing.assert_close(score[:, 9], protected)
            moves = d["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            self.assertTrue(((moves[:, -1:]-moves[:, :8]).abs().amax(-1) >= 1e-5).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_expansion_denominators(self):
        for b, d in self.batches:
            y = d["four_strict"][:, 1]
            empty = ~y[:, :8].any(1)
            predict = d["state"] == 2
            gate = b["boundary"]
            self.assertEqual(int((empty & predict & y[:, 8]).sum()), gate["created"])
            self.assertEqual(int((empty & y[:, 8] & (d["choice"][:, 7] == 8)).sum()), gate["used"])
            cap = d["fault"] == 1
            for i, row in enumerate(b["stats"][4]["rows"]):
                allowed = torch.arange(9) < d["counts"][:, i:i+1]
                self.assertEqual(row["byFault"][0]["available"], int((y & allowed)[cap].any(1).sum()))
                common = y & d["four_strict"][:, 0] & allowed
                self.assertEqual(row["common"]["possible"], int(common[cap].any(1).sum()))
                self.assertEqual(row["common"]["picked"], int(d["strict"][cap, :, i].all(1).sum()))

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
            for k in ("choice", "order", "test", "boundary", "state", "actual"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "four", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
