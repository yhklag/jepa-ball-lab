"""用第69课逐局记录复算提议、放行、重搜和最终验收，不预设新策略一定胜出。"""
import json
import os
import unittest

import torch

import lesson69 as lab
import lesson69_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.previous = json.loads(job.REPORT.with_name("lesson68.json").read_text("utf8"))
        cls.batches = (cls.d, cls.d["confirm"])
        cls.records = []
        for b in (*cls.batches, cls.d["history"]):
            audit = b["audit"] if b is cls.d["history"] else b["stats"][4]["audit"]
            cls.records.append(({k: torch.tensor(v) for k, v in audit.items()}, b["diagnosis"]))

    def test_same_questions_and_held_out_seeds(self):
        seeds = self.d["seeds"]+self.d["confirm"]["seeds"]
        self.assertEqual(seeds, list(job.TEST)+list(job.CHECK))
        held_out = {*seeds, *job.OLD, *job.HISTORY}
        self.assertEqual(len(held_out), 6+len(job.OLD)+len(job.HISTORY))
        for key, ids in self.d.items():
            if key.endswith("Seeds") and key != "oldSeeds":
                self.assertTrue(held_out.isdisjoint(ids), key)
        self.assertEqual(self.d["history"]["seeds"], list(job.HISTORY))
        old = [b["stats"][4]["audit"] for b in (self.previous, self.previous["confirm"])]
        a, q = self.records[-1]
        for key in ("fault", "four_strict", "proof", "diverse", "valid", "trialRatios",
                    "pool", "choice", "reopen", "proposal", "saveProb"):
            before = torch.tensor(old[0][key]+old[1][key])
            if key == "choice":
                self.assertTrue(torch.equal(a[key][:, :3], before[:, [0, 1, 8]]))
            else:
                name = {"reopen": "oldOpen", "proposal": "oldProposal", "saveProb": "oldSave"}.get(key, key)
                torch.testing.assert_close(a[name], before, atol=1e-5, rtol=0.)
        self.assertEqual(q["idle"]["n"], 49)
        reviewed = a["oldSave"][(a["fault"] == 1) & (a["oldProposal"] != 0)]
        self.assertEqual((len(reviewed), len(reviewed.unique())), (115, 1))
        self.assertAlmostEqual(float(reviewed[0]), .165217384696007)

    def test_propose_then_review(self):
        cal = self.d["calibration"]
        for a, _ in self.records:
            c, flag, prior = a["choice"], a["reopen"], a["oldOpen"]
            self.assertEqual(c.shape[1], 9)
            self.assertTrue((c[:, 0] == 0).all() and (c >= 0).all() and (c < a["counts"]).all())
            self.assertTrue(torch.equal(c, a["order"][:, :, 0]))
            self.assertTrue((a["scores"].gather(2, a["order"]).diff(dim=2) <= 0).all())
            self.assertTrue(torch.equal(prior, a["oldSearch"] > self.previous["calibration"]["searchCut"]))
            torch.testing.assert_close(a["searchValue"], a["searchWin"]-a["searchLoss"])
            self.assertTrue(torch.equal(flag, a["searchValue"] > cal["searchCut"]))
            valid = torch.arange(9) < a["valid"][:, None]
            self.assertTrue((a["fullStress"][~valid] == 0).all())
            valid[:, 0] = False
            local = torch.zeros_like(valid).scatter_(1, a["diverse"], True)
            self.assertTrue((local.sum(1) == 3).all() and not (local & ~valid).any())
            n = torch.arange(len(c))
            for i, name, mask in ((6, "local", local), (7, "full", valid)):
                proposal = a[name+"Proposal"]
                self.assertTrue(mask[n, proposal].all() and mask[n, a[name+"First"]].all())
                self.assertTrue(torch.equal(c[:, i], a[name+"Pick"]))
                self.assertTrue(((c[:, i] == 0) | (c[:, i] == proposal)).all())
            for open_, first, prop in ((prior, "priorFirst", "priorProposal"), (flag, "firstPick", "proposal")):
                self.assertTrue(torch.equal(a[first], torch.where(open_, a["fullFirst"], a["localFirst"])))
                self.assertTrue(torch.equal(a[prop], torch.where(open_, a["fullProposal"], a["localProposal"])))
            active = a["oldProposal"] != 0
            self.assertTrue(torch.equal(a["oldProposal"][active], a["priorProposal"][active]))
            self.assertTrue(torch.equal(c[active, 2], c[active, 3]))
            self.assertTrue((c[~active, 2] == 0).all())
            for i, key in enumerate(("priorValue", "singleValue", "multiValue"), 3):
                self.assertTrue(torch.equal(c[:, i], torch.where(a[key] > 0, a["priorProposal"], 0)))
            self.assertTrue(torch.equal(c[:, 5], torch.where(prior, c[:, 7], c[:, 6])))
            self.assertTrue(torch.equal(c[:, 8], torch.where(flag, c[:, 7], c[:, 6])))
            score = a["saveProb"]-a["spoilProb"]-cal["penalty"]*a["lossRisk"]-cal["fee"]
            torch.testing.assert_close(a["guardValue"], score)
            self.assertTrue(torch.equal(c[:, 8], torch.where(score > 0, a["proposal"], 0)))

    def check_quality(self, q, prob, truth):
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())
        self.assertEqual((q["n"], q["positive"], q["distinct"]), (len(prob), int(truth.sum()), len(prob.unique())))
        self.assertAlmostEqual(q["mean"], float(prob.double().mean()), places=6)
        self.assertAlmostEqual(q["brier"], float((prob.double()-truth.double()).square().mean()), places=6)
        diff = prob[truth, None]-prob[~truth]
        if diff.numel():
            auc = (int((diff > 0).sum())+.5*int((diff == 0).sum()))/diff.numel()
            self.assertAlmostEqual(q["auc"], auc, places=6)
        else:
            self.assertIsNone(q["auc"])

    def test_missed_rescues_and_probability(self):
        for audit, q in self.records:
            a = {k: v[audit["fault"] == 1] for k, v in audit.items()}
            y, c = a["four_strict"][:, 1], a["choice"]
            n, old = torch.arange(len(y)), y[:, 0]
            won = y.gather(1, c)
            local = y.gather(1, a["diverse"]).sum(1)
            full = (y & (torch.arange(9) < a["valid"][:, None])).sum(1)
            ways = torch.where(a["oldOpen"], full, local)
            active = a["oldProposal"] != 0
            idle = ~old & ~active & (ways > 0)
            proposed = y[n, a["priorProposal"]]
            self.assertEqual(q["idle"]["n"], int(idle.sum()))
            for k, hit in (("unique", ways == 1), ("raw", y[n, a["priorFirst"]]), ("proposed", proposed),
                           ("approved", won[:, 3]), ("single", won[:, 4]), ("multi", won[:, 5]), ("final", won[:, 8])):
                self.assertEqual(q["idle"][k], int((idle & hit).sum()))
            truth = ~old & proposed
            for k, row in zip(("oldSave", "singleSave", "multiSave"), q["quality"], strict=True):
                self.check_quality(row, a[k][active], truth[active])
            for k, row in zip(("singleSave", "multiSave"), q["qualityAll"], strict=True):
                self.check_quality(row, a[k], truth)
            extra = ~old & (local == 0) & (full > 0)
            self.assertEqual(q["extra"], int(extra.sum()))
            self.assertEqual(q["found"], int((extra & a["reopen"]).sum()))
            self.assertEqual(q["added"], int((extra & won[:, 8]).sum()))
            for i, row in enumerate(q["routes"]):
                self.assertEqual(row["saved"], int((~old & won[:, i]).sum()))
                self.assertEqual(row["spoiled"], int((old & ~won[:, i]).sum()))
                self.assertEqual(row["picked"], int(won[:, i].sum()))
                self.assertEqual(row["changed"], int((c[:, i] != 0).sum()))

    def test_equal_search_and_approval_budgets(self):
        for a, q in self.records:
            cap = a["fault"] == 1
            y, c = a["four_strict"][:, 1], a["choice"]
            won, old = y.gather(1, c), y[:, 0]
            extra = ~old & ~y.gather(1, a["diverse"]).any(1) & (y & (torch.arange(9) < a["valid"][:, None])).any(1)

            def top(score, budget):
                selected = torch.zeros_like(cap)
                # 两批题各自控制次数，不能由一批挪给另一批。
                for batch in torch.arange(len(y)).split(3*job.N):
                    ids = batch[cap[batch]]
                    k = int(budget[ids].sum())
                    selected[ids[score[ids].argsort(descending=True, stable=True)[:k]]] = True
                return selected

            def compare(row, base, result):
                self.assertEqual(row["picked"], int((cap & result).sum()))
                self.assertEqual(row["saved"], int((cap & ~base & result).sum()))
                self.assertEqual(row["spoiled"], int((cap & base & ~result).sum()))

            random = torch.rand(len(y), generator=torch.Generator().manual_seed(69069))
            scores = (a["oldSearch"], random, a["initialValue"], a["searchValue"])
            for score, row in zip(scores, q["matched"], strict=True):
                opened = top(score, a["reopen"])
                self.assertEqual(row["opened"], int(opened.sum()))
                self.assertEqual(row["found"], int((opened & extra).sum()))
                compare(row, won[:, 6], torch.where(opened, won[:, 7], won[:, 6]))
            self.assertEqual(q["matched"][-1]["picked"], int(won[cap, 8].sum()))
            proposed = y[torch.arange(len(y)), a["priorProposal"]]
            for key, row in zip(("oldValue", "priorValue", "singleValue", "multiValue"), q["approvals"], strict=True):
                used = top(a[key], c[:, 2] != 0)
                self.assertEqual(row["used"], int(used.sum()))
                compare(row, old, torch.where(used, proposed, old))
            self.assertEqual(q["approvals"][0]["picked"], int(won[cap, 2].sum()))

    def test_acceptance_and_reliable_repairs(self):
        # 核对各项验收的原始分子和分母。策略未达标和判卷代码算错要分开。
        for batch, (a, _) in zip(self.batches, self.records[:2], strict=True):
            for g in (*batch["stats"], batch["twin"], self.d["legacy"]):
                audit = g["audit"]
                passed, hit, kind = [torch.tensor(audit[k])[:, 0] for k in ("strict", "hit", "kind")]
                for i, row in enumerate(g["rows"]):
                    clean = row["clean"]
                    self.assertEqual(clean["n"], len(passed))
                    self.assertEqual(clean["strict"], int(passed[:, i].sum()))
                    self.assertEqual(clean["hits"], int(hit[:, i].sum()))
                    self.assertEqual(clean["paused"], int((kind[:, i] == 4).sum()))
                    self.assertEqual(row["loss45"], int((passed[:, 0] & ~passed[:, i]).sum()))
            n = torch.arange(len(a["fault"]))
            self.assertTrue(torch.equal(a["fault"], torch.cat([disturbance(job.N, s)[0] for s in batch["seeds"]])))
            self.assertEqual(a["fault"].bincount().tolist(), [0, 128, 128, 128])
            for key in ("strict", "hit"):
                all_four = a["four_"+key]
                pair = torch.stack([all_four[:, 0], all_four[n, a["fault"]]], 1)
                self.assertTrue(torch.equal(pair.gather(2, a["choice"][:, None].expand(-1, 2, -1)), a[key]))
            normal, cap = a["four_strict"][:, :2].unbind(1)
            anchor = a["anchor"]
            bad = normal[n, anchor] & ~a["proof"][n, anchor]
            reliable = bad[:, None] & normal & a["proof"] & cap
            selected = a["fault"] == 1
            for i, row in enumerate(batch["stats"][4]["rows"]):
                limited = row["byFault"][0]
                top = cap[selected].gather(1, a["order"][selected, i, :3]).sum(0).tolist()
                self.assertEqual(limited["n"], 128)
                self.assertEqual(limited["strict"], top[0])
                self.assertEqual(limited["top"], top if i else [top[0], None, None])
                self.assertEqual(batch["repair"][i]["refuted"], int(bad.sum()))
                self.assertEqual(batch["repair"][i]["reliable"], int(reliable[n, a["choice"][:, i]].sum()))
            moves = a["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_incremental_cost(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertGreater(min(clock[k] for k in ("infer", "search", "guard", "train")), 0)
        rates = clock["rates"]
        self.assertAlmostEqual(rates[-1]["seconds"], clock["total"])
        self.assertAlmostEqual(rates[-1]["seconds"], rates[0]["seconds"]+rates[1]["seconds"])
        for r, batches in zip(rates, ((self.d,), (self.d["confirm"],), self.batches), strict=True):
            self.assertAlmostEqual(r["seconds"], r["final"]-r["base"])
            wins = [sum(b["stats"][4]["rows"][i]["byFault"][0]["strict"] for b in batches) for i in (2, 8)]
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
        self.assertEqual(len(d["plays"]), 9)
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
            for k in ("choice", "order", "diverse", "oldOpen", "reopen", "priorProposal", "proposal",
                      "localProposal", "fullProposal", "localPick", "fullPick"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for k in ("searchValue", "singleSave", "multiSave", "saveProb", "spoilProb", "guardValue"):
                torch.testing.assert_close(torch.tensor(p["plan"][k]), torch.tensor(q["plan"][k]))
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("action", "at", "proof", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
