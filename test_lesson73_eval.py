"""第73课。独立核对留出帧误差、搜索权限、首选纠错、真实胜负与新增用时。"""
import json
import unittest

import torch

import lesson73_eval as job
from lesson50_world import disturbance


class Diagnosis(unittest.TestCase):
    def test_added_coverage_and_rescues(self):
        # 新增有解不一定选中，选了名单外赢家也未必是新增解。第2行8号禁用，末行非限幅。
        winners = ([7], [8], [7, 8], [1, 6], [0], [1], [7])
        cap = torch.zeros(len(winners), 9, dtype=torch.bool)
        for i, ids in enumerate(winners):
            cap[i, ids] = True
        valid = torch.tensor([8, 8, 9, 8, 8, 8, 8])
        choice = torch.zeros(7, 10, dtype=torch.long)
        choice[:, 1] = 6
        choice[:, 8:] = torch.tensor([7, 1, 0, 1, 2, 0, 7])[:, None]
        expanded = torch.zeros_like(choice, dtype=torch.bool)
        expanded[:, 7] = True
        expanded[:, 8:] = torch.tensor([1, 1, 1, 1, 0, 0, 1])[:, None]
        order = torch.tensor([[[j]+[k for k in (0, 6, 2, 4, 1, 3, 5, 7, 8) if k != j]
                               for j in row] for row in choice.tolist()])
        errors = torch.tensor([[2., 1], [2, 3], [1, 1], [2, 1], [1, 1], [1, 1], [200, 500]])
        d = dict(fault=torch.tensor([1]*6+[2]), choice=choice, counts=valid[:, None].expand_as(choice),
                 menu=torch.tensor([[0, 6, 2, 4]]*7), valid=valid, order=order, expanded=expanded, check=errors)
        q = job.diagnosis(d, cap, cap)
        self.assertEqual((q["n"], q["available"], q["routes"][2]["coverage"]), (6, 5, 2))
        route = q["routes"][9]
        for k, n in dict(opened=4, coverage=4, added=2, rescued=1, outside=3, picked=2,
                         unique=2, alone=1, saved=2, spoiled=1, net=1).items():
            self.assertEqual(route[k], n, k)
        view = q["vision"]
        self.assertEqual((view["better"], view["worse"], view["tied"]), (2, 1, 3))
        self.assertAlmostEqual(view["uniform"], 9/6, places=6)
        self.assertAlmostEqual(view["weighted"], 8/6, places=6)


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not job.REPORT.is_file():
            raise unittest.SkipTest("尚无第73课实测报告")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.batches = (cls.d, cls.d["confirm"])
        cls.records = [(b["stats"][4]["audit"], b["diagnosis"]) for b in cls.batches]
        cls.records.append((cls.d["history"]["audit"], cls.d["history"]["diagnosis"]))

    def test_held_out_and_replay(self):
        seeds = self.d["seeds"]+self.d["confirm"]["seeds"]
        self.assertEqual(seeds, list(job.TEST+job.CHECK))
        held = {*seeds, *job.HISTORY, *job.OLD}
        self.assertEqual(len(held), len(seeds)+len(job.HISTORY)+len(job.OLD))
        for key, ids in self.d.items():
            if key.endswith("Seeds") and key != "oldSeeds":
                self.assertTrue(held.isdisjoint(ids), key)
        previous = json.loads(job.REPORT.with_name("lesson72.json").read_text("utf8"))
        old = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]
        a, _ = self.records[-1]
        for key in ("fault", "menu", "valid", "four_strict", "proof", "anchor"):
            self.assertEqual(a[key], old[0][key]+old[1][key])
        before = torch.tensor(old[0]["choice"]+old[1]["choice"])
        self.assertTrue(torch.equal(torch.tensor(a["choice"])[:, :3], before[:, [0, 1, 9]]))
        won = torch.tensor(a["four_strict"])[:, 1].gather(1, before)
        misled = torch.where((torch.tensor(a["fault"]) == 1) & won[:, 6] & ~won[:, 8])[0]
        self.assertEqual(len(misled), 3)
        self.assertEqual(self.d["history"]["misled"], misled.tolist())
        # 83/65/26 专指第72课复测的128局限幅，不能把主测或所有故障并入。
        rows = torch.tensor(a["fault"]) == 1
        rows[:len(old[0]["fault"])] = False
        cap = torch.tensor(a["four_strict"])[rows, 1]
        legal = torch.arange(9) < torch.tensor(a["valid"])[rows, None]
        menu = torch.tensor(a["menu"])[rows]
        picked = torch.tensor(a["choice"])[rows, 2:3]
        self.assertEqual(len(cap), 128)
        self.assertEqual(int((cap & legal).any(1).sum()), 83)
        self.assertEqual(int(cap.gather(1, menu).any(1).sum()), 65)
        self.assertEqual(int(cap.gather(1, picked).sum()), 26)

    def test_vision_holdout(self):
        for a, q in self.records:
            observed, predicted = (torch.tensor(a[k]) for k in ("observed", "predicted"))
            self.assertEqual(predicted.shape, (len(observed), 36, 12))
            errors = (predicted[:, :, :8]-observed[:, None, 4:12]).abs().mean(2)
            weight = torch.softmax(-errors.reshape(-1, 2, 18)/.35, dim=2).flatten(1)*.5
            future = predicted[:, :, 8:]
            means = torch.stack([future.mean(1), (weight[:, :, None]*future).sum(1)], 1)
            check = (means-observed[:, None, 12:16]).abs().mean(2)
            for k, expected in (("errors", errors), ("weight", weight), ("check", check)):
                torch.testing.assert_close(torch.tensor(a[k]), expected, rtol=1e-5, atol=1e-5, msg=k)
            selected = torch.tensor(a["fault"]) == 1
            uniform, weighted = torch.tensor(a["check"])[selected].unbind(1)
            view = q["vision"]
            self.assertAlmostEqual(view["uniform"], float(uniform.mean()), places=5)
            self.assertAlmostEqual(view["weighted"], float(weighted.mean()), places=5)
            self.assertEqual(view["better"], int((uniform-weighted > 1e-4).sum()))
            self.assertEqual(view["worse"], int((weighted-uniform > 1e-4).sum()))
            self.assertEqual(view["tied"], int(((weighted-uniform).abs() <= 1e-4).sum()))

    def test_permissions_and_top_two(self):
        cal = self.d["calibration"]
        for a, _ in self.records:
            menu, valid, expanded, order = (torch.tensor(a[k]) for k in ("menu", "valid", "expanded", "order"))
            self.assertTrue((menu[:, 0] == 0).all())
            self.assertTrue((menu.sort(1).values.diff(dim=1) > 0).all())
            self.assertTrue(((menu >= 0) & (menu < valid[:, None])).all())
            self.assertTrue(((valid == 8) | (valid == 9)).all())
            self.assertFalse(expanded[:, :6].any())
            self.assertTrue(expanded[:, 7].all())
            auto = torch.tensor(a["chance"]) >= cal["threshold"]
            self.assertTrue((expanded[:, 8:] == auto[:, None]).all())
            self.assertTrue(torch.equal(torch.tensor(a["choice"]), order[:, :, 0]))
            scores = torch.tensor(a["scores"])
            self.assertTrue(torch.equal(order, scores.argsort(dim=2, descending=True, stable=True)))
            self.assertTrue(torch.equal(order[:, 2, :4].sort(1).values, menu.sort(1).values))
            # 同一开场同一条路线应保持分数，随机和自主只决定是否放入更多对手。
            base, preview = (torch.tensor(a[k]) for k in ("base", "forecast"))
            short = (menu[:, :, None] == torch.arange(9)).any(1)
            for g in range(3, 9):
                allowed = torch.where(expanded[:, g:g+1], torch.arange(9) < valid[:, None], short)
                raw = base+.12*preview[:, min(g-3, 2)]
                torch.testing.assert_close(scores[:, g], raw.masked_fill(~allowed, -10.), rtol=0, atol=2e-6)
            self.assertTrue(torch.equal(torch.tensor(a["front"]), order[:, 8, :2]))
            p = torch.tensor(a["correction"])
            self.assertEqual(p.shape, (len(order), 3, 2))
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertTrue((p.sum(2) <= 1.000001).all())
            net = ((p[:, :, 0]-p[:, :, 1])*torch.tensor(self.d["weights"])).sum(1)
            torch.testing.assert_close(net, torch.tensor(a["net"]))
            expected = order[:, 8].clone()
            swap = net > cal["margin"]
            expected[swap, :2] = expected[swap, :2].flip(1)
            self.assertTrue(torch.equal(expected, order[:, 9]))

    def test_coverage_and_rescues(self):
        for a, q in self.records:
            selected = torch.tensor(a["fault"]) == 1
            cap = torch.tensor(a["four_strict"])[selected, 1]
            c, menu, expanded, valid = (torch.tensor(a[k])[selected] for k in ("choice", "menu", "expanded", "valid"))
            full = (cap & (torch.arange(9) < valid[:, None])).sum(1)
            short = cap.gather(1, menu).sum(1)
            self.assertEqual((q["n"], q["available"]), (len(c), int((full > 0).sum())))
            self.assertEqual(len(q["routes"]), 10)
            outcomes = cap.gather(1, c).float()
            random_gain = float((outcomes[:, 7]-outcomes[:, 5]).mean())*int(expanded[:, 8].sum())
            self.assertAlmostEqual(q["randomExpected"], float(outcomes[:, 5].sum())+random_gain)
            for g, route in enumerate(q["routes"]):
                pick = c[:, g]
                won = cap[torch.arange(len(c)), pick]
                opened = expanded[:, g]
                wins = torch.where(opened, full, short) if g >= 2 else won.long()
                fields = dict(picked=won, coverage=wins > 0, saved=won & ~cap[:, 0], spoiled=~won & cap[:, 0],
                              changed=pick != 0, unique=wins == 1, alone=won & (wins == 1), opened=opened,
                              added=opened & (short == 0) & (full > 0), rescued=opened & (short == 0) & won,
                              outside=opened & (menu != pick[:, None]).all(1))
                self.assertEqual(route["net"], int(won.sum()-cap[:, 0].sum()))
                for key, flag in fields.items():
                    self.assertEqual(route[key], int(flag.sum()), (g, key))

    def test_execution_and_acceptance(self):
        for batch, (a, _) in zip(self.batches, self.records[:2], strict=True):
            for group in (*batch["stats"], batch["twin"], self.d["legacy"]):
                saved = group["audit"]
                c = torch.tensor(saved["choice"])
                self.assertEqual(c.shape, (group["n"], 10))
                self.assertEqual(len(group["rows"]), 10)
                strict, hit, kind = (torch.tensor(saved[k])[:, 0] for k in ("strict", "hit", "kind"))
                for g, row in enumerate(group["rows"]):
                    clean = row["clean"]
                    self.assertEqual(clean["n"], len(c))
                    self.assertEqual(clean["strict"], int(strict[:, g].sum()))
                    self.assertEqual(clean["hits"], int(hit[:, g].sum()))
                    self.assertEqual(clean["paused"], int((kind[:, g] == 4).sum()))
                    self.assertEqual(row["loss45"], int((strict[:, 0] & ~strict[:, g]).sum()))
            fault, choice, anchor, proof = (torch.tensor(a[k]) for k in ("fault", "choice", "anchor", "proof"))
            self.assertTrue(torch.equal(fault, torch.cat([disturbance(job.N, s)[0] for s in batch["seeds"]])))
            self.assertEqual(fault.bincount().tolist(), [0, 128, 128, 128])
            n, selected = torch.arange(len(choice)), fault == 1
            for key in ("strict", "hit"):
                results = torch.tensor(a["four_"+key])
                paired = torch.stack([results[:, 0], results[n, fault]], 1)
                actual = paired.gather(2, choice[:, None].expand(-1, 2, -1))
                self.assertTrue(torch.equal(actual, torch.tensor(a[key])))
            normal, cap = torch.tensor(a["four_strict"])[:, :2].unbind(1)
            refuted = normal[n, anchor] & ~proof[n, anchor]
            reliable = refuted[:, None] & normal & proof & cap
            for g, row in enumerate(batch["stats"][4]["rows"]):
                limited = row["byFault"][0]
                top = torch.tensor(a["order"])[selected, g, :3]
                passed = cap[selected].gather(1, top).sum(0).tolist()
                self.assertEqual((limited["n"], limited["strict"]), (128, passed[0]))
                if g >= 2:
                    self.assertEqual(limited["top"], passed)
                self.assertEqual(batch["repair"][g]["refuted"], int(refuted.sum()))
                self.assertEqual(batch["repair"][g]["reliable"], int(reliable[n, choice[:, g]].sum()))

    def test_costs(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertGreater(clock["train"], 0.)
        self.assertEqual([c["seed"] for c in clock["batches"]], list(job.TEST+job.CHECK))

        def check(r, elapsed, wins):
            self.assertEqual(r["net"], wins)
            if elapsed > 0:
                self.assertAlmostEqual(r["perSecond"], wins/elapsed)
            else:
                self.assertIsNone(r["perSecond"])

        b = torch.tensor([[row["byFault"][0]["strict"] for row in batch["stats"][4]["rows"]]
                          for batch in self.batches])
        rates = clock["rates"]
        elapsed = torch.tensor([c["repeats"] for c in clock["batches"]], dtype=torch.float64)
        self.assertEqual(elapsed.shape, (6, 3, 10))
        times = elapsed.median(1).values.reshape(2, 3, 10).sum(1)
        for rate, t in zip(rates, (*times, times.sum(0)), strict=True):
            self.assertAlmostEqual(rate["base"], float(t[2]))
            self.assertAlmostEqual(rate["final"], float(t[9]))
            self.assertAlmostEqual(rate["seconds"], float(t[9]-t[2]))
        for rate, counts in zip(rates, (*b, b.sum(0)), strict=True):
            check(rate, rate["seconds"], int(counts[9]-counts[2]))
        rows = clock["groups"]
        self.assertEqual(rows[:2], [None, None])
        self.assertEqual(len(rows), 10)
        for g, row in enumerate(rows[2:], 2):
            self.assertAlmostEqual(row["seconds"], float(times[:, g].sum()))
            self.assertAlmostEqual(row["delta"], row["seconds"]-rows[2]["seconds"])
            check(row, row["delta"], int((b[:, g]-b[:, 2]).sum()))
        self.assertAlmostEqual(rows[9]["delta"], rates[2]["seconds"])
        self.assertEqual([(s["source"], s["target"]) for s in clock["increments"]],
                         [(3, 4), (4, 5), (5, 7), (5, 8), (6, 8), (8, 9)])
        for step in clock["increments"]:
            i, j = step["source"], step["target"]
            seconds = float((times[:, j]-times[:, i]).sum())
            self.assertAlmostEqual(step["seconds"], seconds)
            check(step, seconds, int((b[:, j]-b[:, i]).sum()))


if __name__ == "__main__":
    unittest.main()
