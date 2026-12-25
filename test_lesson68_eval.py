"""从第68课逐局记录复算重搜、首选纠错、保护否决和增量成本。"""
import json
import os
import unittest

import torch

import lesson68 as lab
import lesson68_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.previous = json.loads(job.REPORT.with_name("lesson67.json").read_text("utf8"))
        cls.batches = (cls.d, cls.d["confirm"])

    def test_seed_split_and_previous_mistakes(self):
        seeds = [*self.d["seeds"], *self.d["confirm"]["seeds"]]
        self.assertEqual(seeds, list(job.TEST)+list(job.CHECK))
        self.assertEqual(len(set(seeds)), 6)
        held_out = {*seeds, *job.OLD, *job.HISTORY}
        self.assertEqual(len(held_out), len(seeds)+len(job.OLD)+len(job.HISTORY))
        for name, ids in self.d.items():
            if name.endswith("Seeds") and name != "oldSeeds":
                self.assertTrue(held_out.isdisjoint(ids), name)
        rule = self.d["calibration"]
        self.assertLessEqual(20*rule["lost"], rule["wins"])
        h = self.d["history"]
        self.assertEqual(h["seeds"], list(job.HISTORY))
        old = [b["stats"][4]["audit"] for b in (self.previous, self.previous["confirm"])]
        for k in ("fault", "four_strict", "diverse", "valid", "proof"):
            self.assertEqual(h["audit"][k], old[0][k]+old[1][k])
        cols = torch.tensor(old[0]["choice"]+old[1]["choice"])
        self.assertTrue(torch.equal(torch.tensor(h["audit"]["choice"])[:, [0, 1, 2, 4]], cols[:, [0, 1, 8, 7]]))
        q = h["diagnosis"]
        self.assertEqual((q["extra"], q["priorExtra"], q["priorVeto"]), (45, 0, 16))

    def test_decisions_and_scope(self):
        rule = self.d["calibration"]
        cut = self.previous["calibration"]["chanceCut"]
        for b in self.batches:
            a = {k: torch.tensor(v) for k, v in b["stats"][4]["audit"].items()}
            c, opened = a["choice"], a["reopen"]
            torch.testing.assert_close(a["searchWin"]-a["searchLoss"], a["searchValue"])
            self.assertTrue(torch.equal(opened, a["searchValue"] > rule["searchCut"]))
            self.assertTrue((c < a["counts"]).all() and (c >= 0).all())
            self.assertTrue(torch.equal(a["order"][:, :, 0], c))
            self.assertTrue((a["scores"].gather(2, a["order"]).diff(dim=2) <= 0).all())
            full = torch.arange(9) < a["valid"][:, None]
            self.assertTrue((a["fullStress"][~full] == 0).all())
            full[:, 0] = False
            menu = torch.zeros_like(full).scatter_(1, a["diverse"], True)
            self.assertTrue((menu.sum(1) == 3).all() and not (menu & ~full).any())
            for name, mask, chance in (("local", menu, a["chance"]), ("full", full, a["chance"]+a["outside"])):
                score = a[name+"Win"]+a[name+"Solo"]
                top = score.masked_fill(~mask, -torch.inf).argmax(1)
                self.assertTrue(torch.equal(a[name+"Pick"], torch.where(chance > cut, top, 0)))
            self.assertTrue(torch.equal(c[:, 3], a["localPick"]))
            for i, flag in ((4, a["oldOpen"]), (5, opened)):
                self.assertTrue(torch.equal(c[:, i], torch.where(flag, a["fullPick"], a["localPick"])))
            first, proposal = c[:, 5], c[:, 6]
            self.assertTrue(torch.equal(first != 0, proposal != 0))
            space = torch.where(opened[:, None], full, menu)
            gain, challenger = a["pairGain"].masked_fill(~space, -torch.inf).max(1)
            swap = (first != 0) & (gain > rule["pairCut"])
            self.assertTrue(torch.equal(proposal, torch.where(swap, challenger, first)))
            net = a["saveProb"]-a["spoilProb"]-rule["penalty"]*a["lossRisk"]-rule["fee"]
            use = proposal != 0
            torch.testing.assert_close(net[use], a["guardValue"][use])
            for i, key in ((7, "fixedValue"), (8, "guardValue")):
                self.assertTrue(torch.equal(c[:, i], torch.where(a[key] > 0, proposal, 0)))

    def test_equal_search_and_counterfactuals(self):
        for b in (*self.batches, self.d["history"]):
            a = b["audit"] if b is self.d["history"] else b["stats"][4]["audit"]
            q = b["diagnosis"]
            cap = torch.tensor(a["fault"]) == 1
            y = torch.tensor(a["four_strict"])[cap, 1]
            c = torch.tensor(a["choice"])[cap]
            won = y.gather(1, c)
            old = y[:, 0]
            local = y.gather(1, torch.tensor(a["diverse"])[cap]).sum(1)
            total = (y & (torch.arange(9) < torch.tensor(a["valid"])[cap, None])).sum(1)
            extra = ~old & (local == 0) & (total > 0)
            veto = ~old & (c[:, 2] == 0) & won[:, 4]
            opened = torch.tensor(a["reopen"])[cap]
            estimates = torch.tensor(a["saveProb"])[cap][c[:, 6] != 0]
            self.assertEqual(q["reviewed"], len(estimates))
            self.assertEqual(q["distinctSave"], len(estimates.unique()))
            if len(estimates):
                self.assertAlmostEqual(q["meanSave"], float(estimates.mean()))
            self.assertEqual(q["extra"], int(extra.sum()))
            self.assertEqual(q["found"], int((extra & opened).sum()))
            self.assertEqual(q["added"], int((extra & won[:, 8]).sum()))
            self.assertEqual(q["priorVeto"], int(veto.sum()))
            self.assertEqual(q["restored"], int((veto & won[:, 8]).sum()))
            for m in q["matched"]:
                self.assertEqual(m["opened"], int(opened.sum()))
                self.assertEqual(m["picked"], int(won[:, 3].sum())+m["saved"]-m["spoiled"])
            self.assertEqual(q["matched"][2]["picked"], int(won[:, 5].sum()))
            ways = torch.where(opened, total, local)
            wrong = ~old & (c[:, 5] != 0) & ~won[:, 5] & (ways > 0)
            pair = q["pair"]
            self.assertEqual(pair["wrong"], int(wrong.sum()))
            self.assertEqual(pair["corrected"], int((wrong & won[:, 6]).sum()))
            self.assertEqual(pair["uniqueFixed"], int((wrong & (ways == 1) & won[:, 6]).sum()))
            self.assertEqual(pair["spoiled"], int((won[:, 5] & ~won[:, 6]).sum()))
            for i, guard in enumerate(q["guards"], 7):
                denied = (c[:, 6] != 0) & (c[:, i] == 0)
                self.assertEqual(guard["veto"], int(denied.sum()))
                self.assertEqual(guard["falseVeto"], int((denied & ~old & won[:, 6]).sum()))
                self.assertEqual(guard["protected"], int((denied & old & ~won[:, 6]).sum()))
                self.assertEqual(guard["saved"], int((~old & won[:, i]).sum()))
                self.assertEqual(guard["spoiled"], int((old & ~won[:, i]).sum()))

    def test_execution_and_repair(self):
        for b in self.batches:
            group = b["stats"][4]
            a = {k: torch.tensor(v) for k, v in group["audit"].items()}
            n = torch.arange(len(a["fault"]))
            self.assertTrue(torch.equal(a["fault"], torch.cat([disturbance(job.N, s)[0] for s in b["seeds"]])))
            self.assertEqual(a["fault"].bincount().tolist(), [0, 128, 128, 128])
            for k in ("strict", "hit"):
                all_four = a["four_"+k]
                pair = torch.stack([all_four[:, 0], all_four[n, a["fault"]]], 1)
                selected = pair.gather(2, a["choice"][:, None].expand(-1, 2, -1))
                self.assertTrue(torch.equal(selected, a[k]))
            normal, cap = a["four_strict"][:, :2].unbind(1)
            anchor = a["anchor"]
            bad = normal[n, anchor] & ~a["proof"][n, anchor]
            reliable = bad[:, None] & normal & a["proof"] & cap
            for i, row in enumerate(group["rows"]):
                win = (a["fault"] == 1) & a["strict"][:, 1, i]
                self.assertEqual(row["byFault"][0]["strict"], int(win.sum()))
                self.assertEqual(b["diagnosis"]["routes"][i]["picked"], int(win.sum()))
                self.assertEqual(b["repair"][i]["refuted"], int(bad.sum()))
                self.assertEqual(b["repair"][i]["reliable"], int(reliable[n, a["choice"][:, i]].sum()))
            moves = a["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_added_seconds(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertGreater(min(clock[k] for k in ("infer", "search", "guard", "train")), 0)
        rates = clock["rates"]
        self.assertAlmostEqual(rates[-1]["seconds"], clock["total"])
        self.assertAlmostEqual(rates[-1]["seconds"], rates[0]["seconds"]+rates[1]["seconds"])
        for r, batches in zip(rates, ((self.d,), (self.d["confirm"],), self.batches), strict=True):
            self.assertAlmostEqual(r["seconds"], r["final"]-r["base"])
            groups = [b["stats"][4]["rows"] for b in batches]
            wins = [sum(rows[i]["byFault"][0]["strict"] for rows in groups) for i in (2, 8)]
            self.assertEqual(r["net"], wins[1]-wins[0])
            if r["seconds"] > 0:
                self.assertAlmostEqual(r["perSecond"], r["net"]/r["seconds"])
            else:
                self.assertIsNone(r["perSecond"])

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
            for k in ("choice", "order", "diverse", "reopen", "firstPick", "proposal", "priorFinal"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for k in ("searchValue", "pairGain", "fixedValue", "guardValue"):
                torch.testing.assert_close(torch.tensor(p["plan"][k]), torch.tensor(q["plan"][k]))
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("action", "at", "proof", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
