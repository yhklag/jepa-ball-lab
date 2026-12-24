"""从第58课实录复算组间反例、分歧判断、预算与封存排序。"""
import json
import os
import unittest

import torch

import lesson58 as lab
import lesson58_eval as job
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
        self.assertEqual(self.model["margin"], self.d["margin"])
        self.assertEqual(self.model["samples"], 512)
        self.assertEqual(len(self.model["models"]), 5)
        prior = json.loads(job.last.REPORT.read_text("utf8"))
        for k in ("hit", "kind", "strict"):
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 8]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, [0, 2]]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict")}
        replay = job.replay(prior, r)
        for k in ("audit", "quality", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(self.d["legacy"]["rows"][2]["loss45"], 79)

    def test_two_baselines_and_pairs(self):
        for _, d in self.batches:
            choice, opponent = d["choice"], d["opponent"]
            allowed = d["state"] == 2
            self.assertFalse(choice[:, 0].any())
            self.assertTrue(torch.equal(choice[:, 1], torch.where(allowed, 8, opponent)))
            self.assertTrue(torch.equal(choice[:, 5], opponent))
            for i, win, loss in ((2, "win", "loss"), (3, "plainWin", "plainLoss"), (4, "gain", "drop")):
                take = allowed & (d[win] > d[loss])
                self.assertTrue(torch.equal(choice[:, i], torch.where(take, 8, opponent)))
            for i in range(10):
                expect = torch.zeros_like(allowed) if i in (0, 5) else allowed
                self.assertTrue(torch.equal(d["counts"][:, i] == 9, expect))

    def test_gate_for_each_paired_difference(self):
        for b, d in self.batches:
            choice = d["choice"]
            members = d["members"]
            torch.testing.assert_close(d["joint"], members.mean(2))
            proposal = choice[:, 7]
            for i, key in ((6, "product"), (7, "joint")):
                x = d[key].clone()
                x[d["state"] != 2, 8] = -1.
                self.assertTrue(torch.equal(choice[:, i], x.argmax(1)))
            row = torch.arange(len(proposal))
            diff = members[row, proposal]-members[:, 0]
            torch.testing.assert_close(d["deltas"], diff)
            mean, sd = diff.mean(1), diff.std(1, unbiased=False)
            torch.testing.assert_close(mean, d["mean"])
            torch.testing.assert_close(sd, d["sd"])
            torch.testing.assert_close(mean-sd, d["lower"])
            for i, effect in ((8, mean), (9, mean-sd)):
                use = effect > self.model["margin"]
                self.assertTrue(torch.equal(choice[:, i], torch.where(use, proposal, 0)))
                self.assertEqual(b["review"][i]["veto"], int((~use & (proposal != 0)).sum()))
            self.assertFalse(((choice[:, 9] != 0) & (choice[:, 8] == 0)).any())

    def test_repair_and_selection_denominators(self):
        for b, d in self.batches:
            n = torch.arange(len(d["anchor"]))
            a, y = d["four_strict"][:, :2].unbind(1)
            proof = d["proof"]
            failed = a[n, d["anchor"]] & ~proof[n, d["anchor"]]
            triple = a & proof & y
            fixed = ~y[:, :8].any(1) & y[:, 8] & (d["flat"] == 2)
            for i, j in enumerate(d["choice"].T):
                self.assertEqual(int((triple[n, j] & failed).sum()), b["repair"][i]["reliable"])
                self.assertEqual(int(failed.sum()), b["repair"][i]["refuted"])
                self.assertEqual(int(fixed.sum()), b["creation"][i]["fixed"])
                self.assertEqual(int((fixed & (j == 8)).sum()), b["creation"][i]["fixedUsed"])
                self.assertEqual(int(triple[n, j].sum()), b["review"][i]["triple"])
                self.assertEqual(int((a[:, 0] & ~a[n, j]).sum()), b["review"][i]["spoiled"])
                allowed = torch.arange(9) < d["counts"][:, i:i+1]
                can = (y & allowed)[d["fault"] == 1].any(1)
                self.assertEqual(int(can.sum()), b["stats"][4]["rows"][i]["byFault"][0]["available"])
            for k in ("product", "joint"):
                self.assertAlmostEqual(float((d[k].double()-triple.double()).square().mean()), b["quality"][k])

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
            order = d["scores"].argsort(dim=2, descending=True, stable=True)
            self.assertTrue(torch.equal(order, d["order"]))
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
            for k in ("choice", "order", "test", "state", "hasCap", "givenCap", "actual", "ratios", "opponent", "deltas"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "members", "probs", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
