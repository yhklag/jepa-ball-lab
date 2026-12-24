"""从第66课实录核对名单、价值分解、动作预算和计时。"""
import json
import os
import unittest

import torch

import lesson66 as lab
import lesson66_eval as job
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
            ref = torch.tensor(prior["legacy"]["audit"][k])[:, 0, [0, 1, 7, 10]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :4]))
        history = self.d["history"]
        r = {k: torch.tensor(v) for k, v in history["audit"].items() if k not in ("proof", "four_strict", "fault")}
        replay = job.replay(prior, r, self.model["baseFail"])
        for k in ("audit", "diagnosis", "creation", "repair", "review"):
            self.assertEqual(replay[k], history[k])
        self.assertEqual(history["diagnosis"]["possible"], 67)
        self.assertEqual(history["diagnosis"]["routes"][3]["saved"], 1)
        self.assertTrue(torch.equal(r["diverse"], torch.cat([torch.tensor(b["stats"][4]["audit"]["diverse"])
                                                            for b in (prior, prior["confirm"])])))

    def test_training_pairs(self):
        previous = job.archive.load_model()
        y = torch.tensor(previous["evidence"]["real"])
        labels = self.d["training"]
        self.assertEqual(labels["fail"]["n"], y[:, 0].numel())
        self.assertEqual(labels["fail"]["positive"], int((~y[:, 0]).sum()))
        self.assertEqual(labels["fragile"]["n"], labels["fail"]["positive"])
        self.assertEqual(labels["pooled"]["n"]+labels["harm"]["n"], previous["training"]["comparisons"])
        self.assertEqual(labels["pooled"]["positive"], int((y[:, 1:] & ~y[:, :1]).sum()))
        self.assertEqual(labels["harm"]["positive"], int((~y[:, 1:] & y[:, :1]).sum()))
        for key in ("n", "positive"):
            self.assertEqual(labels["bothSave"][key]+labels["capSave"][key], labels["pooled"][key])

    def test_risk_and_guard(self):
        cal = self.d["calibration"]
        for k in ("fixed", "dynamic"):
            self.assertLessEqual(20*cal[k]["lost"], cal["wins"])
        for _, d in self.batches:
            f, w = d["fail"][:, None], d["fragile"][:, None]
            for k in ("fail", "fragile", "bothSave", "capSave", "rescue", "spoil", "harm"):
                self.assertTrue(((d[k] >= 0) & (d[k] <= 1)).all(), k)
            torch.testing.assert_close(d["rescue"], f*(w*d["capSave"]+(1-w)*d["bothSave"]))
            torch.testing.assert_close(d["spoil"], (1-f)*d["harm"])
            torch.testing.assert_close(d["gain"], d["rescue"]-d["spoil"])
            cost = cal["fee"]+cal["penalty"]*d["risk"]
            cost[:, 0] = 0
            torch.testing.assert_close(d["safe"], d["gain"]-cost)
            mult = ((1-f)/(1-self.d["baseFail"])).clamp_max(2.)
            torch.testing.assert_close(d["adaptive"], d["gain"]-cost*mult)
            menu = d["diverse"]
            for i, k in enumerate(("flatGain", "pooledGain", "gain", "safe", "adaptive"), 4):
                best, pos = d[k].gather(1, menu).max(1)
                predicted = torch.where(best > 0, menu[torch.arange(len(menu)), pos], 0)
                self.assertTrue(torch.equal(predicted, d["choice"][:, i]))
            self.assertEqual(d["stress"].shape, (384, 6, 8))
            self.assertEqual(d["trialRatios"].shape, (384, 8))

    def test_rescue_and_matched_count(self):
        history = self.d["history"]
        for b, d in self.batches+[(history, {k: torch.tensor(v) for k, v in history["audit"].items()})]:
            a = b["diagnosis"]
            mask = d["fault"] == 1
            cap = d["four_strict"][:, 1]
            won = cap.gather(1, d["choice"])
            possible = ~cap[:, 0] & cap.gather(1, d["diverse"]).any(1) & mask
            normal = d["four_strict"][:, 0]
            anchor = d["anchor"][:, None]
            refuted = (normal & ~d["proof"]).gather(1, anchor)
            for i, repair in enumerate(b["repair"]):
                available = torch.arange(9) < d["counts"][:, i:i+1]
                ok = refuted & normal & d["proof"] & cap
                self.assertEqual(repair["possible"], int((ok & available).any(1).sum()))
                self.assertEqual(repair["allNinePossible"], int(ok.any(1).sum()))
            self.assertEqual(a["possible"], int(possible.sum()))
            self.assertEqual(a["possible"], sum(item["possible"] for item in a["bins"]))
            self.assertEqual(a["possible"], a["both"]+a["fragile"])
            route = a["routes"][8]
            self.assertEqual(route["saved"], int((possible & won[:, 8]).sum()))
            self.assertEqual(route["spoiled"], int((mask & cap[:, 0] & ~won[:, 8]).sum()))
            self.assertEqual(route["saved"], route["savedBoth"]+route["savedFragile"])
            self.assertEqual(a["possible"]-route["saved"], sum(a["missed"][k] for k in ("noGain", "veto", "wrong")))
            self.assertEqual(route["changed"], sum(a["backup"]))
            self.assertEqual(route["changed"], a["onOldWin"]+a["noOption"]+a["onPossible"])
            self.assertEqual(a["onPossible"], route["saved"]+a["missed"]["wrong"])
            self.assertEqual(a["onOldWin"], int((mask & cap[:, 0] & (d["choice"][:, 8] != 0)).sum()))
            self.assertLessEqual(a["informedTop"], a["possible"])
            self.assertEqual(route["changed"], a["matched"]["changed"])
            self.assertEqual(route["picked"], a["first"]+route["net"])
            self.assertGreaterEqual(a["possible"], a["splitTop"])
            fixed = torch.zeros(len(mask), dtype=torch.long)
            for start in range(0, len(mask), 384):
                part = slice(start, start+384)
                use = torch.where(mask[part])[0]+start
                k = int((d["choice"][use, 8] != 0).sum())
                ordered = d["safe"][use].gather(1, d["diverse"][use])
                for i in sorted(range(len(use)), key=lambda i: -float(ordered[i].max()))[:k]:
                    fixed[use[i]] = d["diverse"][use[i], ordered[i].argmax()]
            self.assertEqual(a["matched"]["picked"], int(cap[mask, fixed[mask]].sum()))

    def test_timing(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))
        for row in [clock, *clock["batches"]]:
            self.assertAlmostEqual(row["total"], row["infer"]+row["guard"])
            self.assertGreater(min(row[k] for k in ("base", "infer", "guard")), 0)
        self.assertGreater(clock["train"], 0)
        self.assertEqual(clock, job.timing(self.model, clock["batches"], self.d, self.d["confirm"]))
        full = clock["rates"][-1]
        self.assertEqual(full["net"], sum(r["net"] for r in clock["rates"][:2]))
        self.assertAlmostEqual(full["perSecond"], full["net"]/clock["total"])
        self.assertEqual(full["net"], sum(b["diagnosis"]["routes"][8]["picked"]-
                                          b["diagnosis"]["routes"][3]["picked"] for b, _ in self.batches))
        for row in clock["batches"]:
            self.assertEqual(row["total"], sorted(r["total"] for r in row["repeats"])[1])

    def test_grading_and_budget(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            rows = b["stats"][4]["rows"]
            self.assertEqual(rows[0]["byFault"][0]["top"][1:], [None, None])
            self.assertIsNotNone(rows[8]["byFault"][0]["top"][2])
            for k, v in job.diagnose(d, self.model["baseFail"]).items():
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
            for k in ("choice", "order", "test", "top5", "trialRatios", "stress", "diverse", "fail",
                      "fragile", "weight", "bothSave", "capSave", "harm", "rescue", "spoil", "gain", "risk",
                      "flatGain", "pooledGain", "safe", "adaptive", "baseFail", "penalty", "fee"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("score", "rank", "caps", "testScore", "proof", "action", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
