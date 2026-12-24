"""从第59课实录复算组间反例、分歧判断、预算与封存排序。"""
import json
import os
import unittest

import torch

import lesson59 as lab
import lesson59_eval as job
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
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 9, 4]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :4]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict")}
        replay = job.replay(prior, r)
        for k in ("audit", "budget", "challenge", "ranking", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(self.d["legacy"]["rows"][2]["loss45"], 0)

    def test_two_baselines_and_pairs(self):
        for _, d in self.batches:
            choice, opponent = d["choice"], d["opponent"]
            allowed = d["state"] == 2
            self.assertFalse(choice[:, 0].any())
            self.assertTrue(torch.equal(choice[:, 1], torch.where(allowed, 8, opponent)))
            for i, win, loss in ((3, "gain", "drop"), (4, "bestGain", "bestDrop")):
                take = allowed & (d[win] > d[loss])
                self.assertTrue(torch.equal(choice[:, i], torch.where(take, 8, opponent)))
            for i in range(11):
                expect = torch.zeros_like(allowed) if i == 0 else allowed
                self.assertTrue(torch.equal(d["counts"][:, i] == 9, expect))

    def test_gate_for_each_paired_difference(self):
        for b, d in self.batches:
            choice = d["choice"]
            members = d["members"]
            torch.testing.assert_close(d["rank"], members.mean(2))
            proposal = d["proposal"]
            self.assertTrue((proposal > 0).all())
            for i, key in ((5, "point"), (6, "rank")):
                x = d[key].clone()
                x[d["state"] != 2, 8] = -torch.inf
                self.assertTrue(torch.equal(choice[:, i], x.argmax(1)))
            row = torch.arange(len(proposal))
            diff = members[row, proposal]-members[:, 0]
            torch.testing.assert_close(d["deltas"], diff)
            mean, sd = diff.mean(1), diff.std(1, unbiased=False)
            torch.testing.assert_close(mean, d["mean"])
            torch.testing.assert_close(sd, d["sd"])
            torch.testing.assert_close(mean-sd, d["lower"])
            self.assertTrue(torch.equal(proposal, x[:, 1:].argmax(1)+1))
            self.assertTrue(torch.equal(choice[:, 10], torch.where(d["lower"] > self.model["margin"], proposal, 0)))
            for i, pos in enumerate(d["positions"].T, 7):
                self.assertTrue(torch.equal(choice[:, i], torch.where(pos <= d["seats"], proposal, 0)))
                self.assertEqual((choice[:, i] != 0).view(-1, 128).sum(1).tolist(), [2, 2, 3])
                self.assertEqual(b["review"][i]["veto"], 377)
            for i, metric in enumerate((d["mean"], d["lower"]), 1):
                order = metric.view(-1, 128).argsort(dim=1, descending=True, stable=True)
                self.assertTrue(torch.equal(order.argsort(1).flatten()+1, d["positions"][:, i]))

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
            for i, key in ((8, "mean"), (9, "lower")):
                j = d["choice"][:, i]
                self.assertEqual(b["budget"][0][key],
                                 dict(normal=int(a[n, j].sum()), cap=int(y[n, j].sum()),
                                      reliable=int((failed & triple[n, j]).sum())))
            self.assertEqual([t["k"] for t in b["budget"]], [7, 24, 48])

    def test_limits_of_a_gate_with_one_proposal(self):
        # 如果旧方案和固定提议都失败，任何只在两者间选择的门槛都无法挽救。
        for _, d in self.batches:
            cap = d["four_strict"][:, 1]
            win = cap[:, 0] | cap[torch.arange(len(cap)), d["proposal"]]
            allowed = torch.arange(9) < d["counts"][:, 9:10]
            self.assertFalse((win & ~(cap & allowed).any(1)).any())
            for i in (7, 8, 9, 10):
                selected = cap[torch.arange(len(cap)), d["choice"][:, i]]
                self.assertFalse((selected & ~win).any())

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
            for k in ("choice", "order", "test", "state", "hasCap", "givenCap", "actual", "ratios", "opponent", "positions", "deltas"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "members", "point", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
