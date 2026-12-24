"""从第57课实录复算组间反例、边界判断、预算与封存排序。"""
import json
import os
import unittest

import torch

import lesson57 as lab
import lesson57_eval as job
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
        for key in ("cut", "oldCut", "threshold"):
            self.assertEqual(self.model[key], self.d[key])
        self.assertEqual(self.model["margin"], self.d["margin"])
        self.assertEqual(self.model["samples"], 512)
        prior = json.loads(job.last.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, job.BASES]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :5]))
        history = self.d["history"]
        a = {k: torch.tensor(v) for k, v in history["audit"].items()}
        replay = job.replay(prior, {k: v for k, v in a.items() if k not in ("proof", "four_strict")})
        self.assertEqual(list(replay["seeds"]), history["seeds"])
        for k in ("audit", "boundary", "creation", "repair"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(history["boundary"]["flat"][1][1], 0)
        self.assertEqual(history["creation"][2]["fixedUsed"], 3)

    def test_reliable_requires_same_candidate_in_three_conditions(self):
        for b, d in self.batches:
            n = torch.arange(len(d["choice"]))
            a = d["anchor"]
            normal, limited = d["four_strict"][:, :2].unbind(1)
            bad = normal[n, a] & ~d["proof"][n, a]
            passes = normal & limited & d["proof"]
            for i, r in enumerate(b["repair"]):
                self.assertEqual(int(bad.sum()), r["refuted"])
                self.assertEqual(int((bad & passes[n, d["choice"][:, i]]).sum()), r["reliable"])
                self.assertLessEqual(r["reliable"], r["retained"])
                self.assertLessEqual(r["retained"], r["repaired"])
                self.assertLessEqual(r["reliable"], r["possible"])

    def test_pair_only_overrides_extra_action(self):
        for _, d in self.batches:
            self.assertTrue(((d["win"] >= 0) & (d["loss"] >= 0) & (d["win"]+d["loss"] <= 1.000001)).all())
            torch.testing.assert_close(d["net"], d["win"]-d["loss"])
            score = d["scores"]
            torch.testing.assert_close(score[:, 7, :8], score[:, 8, :8])
            torch.testing.assert_close(score[:, 7, :8].argmax(1), d["opponent"])
            use = (d["state"] == 2) & (d["net"] > self.model["threshold"])
            self.assertTrue(torch.equal(d["choice"][:, 8], torch.where(use, 8, d["opponent"])))

    def test_matched_computational_budget(self):
        for _, d in self.batches:
            score = d["scores"]
            torch.testing.assert_close(score[:, 5, :8], score[:, 2, :8])
            for i, k in ((6, "near"), (7, "caps")):
                self.assertEqual(d[k].size(2), 2)
                v = torch.cat([d["normal"][..., None], d["same"][..., None], d[k]], 2)
                base = score[:, 3]-.22*d["same"]-.10*torch.minimum(d["same"], d["normal"])
                expected = base+.22*v.amin(2)+.10*v.mean(2)
                mask = torch.arange(9) < d["counts"][:, i:i+1]
                torch.testing.assert_close(score[:, i][mask], expected[mask])

    def test_grading_and_eligibility(self):
        for batch, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], batch["stats"][4]["rows"])
            for k, v in job.diagnose(d).items():
                self.assertEqual(batch[k], v)
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertTrue(torch.equal(d["fault"], torch.cat([disturbance(job.N, s)[0] for s in batch["seeds"]])))
            self.assertTrue(torch.equal(d["state"], job.classify(d["stages"], self.d["cut"])))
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
            self.assertTrue((d["counts"][:, :2] == 8).all())
            self.assertTrue((d["counts"][:, 3] == 9).all())
            for i in (2, 4, 5, 6, 7, 8, 9):
                self.assertTrue(torch.equal(d["counts"][:, i] == 9, d["flat" if i < 5 else "state"] == 2))
            self.assertTrue((d["choice"] < d["counts"]).all())
            protected = score[:, 8].clone()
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
            fixed = empty & y[:, 8] & (d["flat"] == 2)
            for i, c in enumerate(b["creation"]):
                used = d["choice"][:, i] == 8
                self.assertEqual(int((fixed & used).sum()), c["fixedUsed"])
                self.assertEqual(int((empty & y[:, 8] & used).sum()), c["used"])
                self.assertEqual(int((empty & y[:, 8] & (d["counts"][:, i] == 9)).sum()), c["created"])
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
            for k in ("choice", "order", "test", "state", "hasCap", "givenCap", "actual", "ratios", "opponent", "net"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "near", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
