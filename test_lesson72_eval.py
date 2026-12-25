"""第72课验收。独立复算四条路线漏选、按轮停算、实际胜负及新增时间。"""
import json
import unittest

import torch

import lesson72_eval as job
from lesson50_world import disturbance


class Diagnosis(unittest.TestCase):
    def test_missed_winners_and_stopping(self):
        # 0号错退两次，最高非零是2号而非菜单的6号。另有非零输家、名单外解、禁用8号及非限幅题。
        winners = ([2], [6], [0], [2, 4], [0], [7], [8], [2])
        cap = torch.zeros(len(winners), 9, dtype=torch.bool)
        for i, ids in enumerate(winners):
            cap[i, ids] = True
        choice = torch.tensor([0, 0, 2, 4, 0, 0, 0, 0])[:, None].repeat(1, 10)
        choice[:, 0], choice[:, 1] = 0, 6
        order = torch.tensor([[[j]+[k for k in (2, 6, 0, 4, 1, 3, 5, 7, 8) if k != j]
                               for j in row] for row in choice.tolist()])
        panels = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 1, 1], [0, 1, 1]]).repeat(8, 1, 1)
        for i in range(8):
            panels[i, 1::2, i % 4:] = -1
        data = dict(fault=torch.tensor([1]*7+[2]), choice=choice, counts=torch.full_like(choice, 8), order=order,
                    menu=torch.tensor([[0, 6, 2, 4]]*8), valid=torch.full((8,), 8), panels=panels)
        q = job.diagnosis(data, cap, cap)
        self.assertEqual(q["n"], 7)
        self.assertEqual(q["available"], 6)
        self.assertEqual(q["routes"][9]["coverage"], 5)
        self.assertEqual(q["routes"][9]["alone"], 1)
        missed = q["missed"][9]
        self.assertEqual([missed[k] for k in ("miss", "returned", "first", "lower", "wrong")], [3, 2, 1, 1, 1])
        self.assertEqual([r["rounds"] for r in q["compute"]], [21, 9, 21, 9])
        self.assertEqual([r["switched"] for r in q["compute"]], [0, 0, 7, 3])
        self.assertEqual(q["compute"][3]["hist"], [2, 2, 2, 1])


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not job.REPORT.is_file():
            raise unittest.SkipTest("尚无第72课实测报告")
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
        previous = json.loads(job.REPORT.with_name("lesson71.json").read_text("utf8"))
        old = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]
        a, q = self.records[-1]
        for key in ("fault", "menu", "valid", "four_strict", "proof"):
            self.assertEqual(a[key], old[0][key]+old[1][key])
        before = torch.tensor(old[0]["choice"]+old[1]["choice"])
        self.assertTrue(torch.equal(torch.tensor(a["choice"])[:, :4], before[:, [0, 1, 9, 6]]))
        # 仅对前课历史复现指定绝对数字，新题不预设实验成功。
        m = q["missed"][2]
        self.assertEqual([m[k] for k in ("miss", "returned", "first", "lower", "wrong")], [73, 66, 34, 32, 7])

    def test_coverage_and_missed_choices(self):
        for a, q in self.records:
            rows = torch.tensor(a["fault"]) == 1
            normal, cap = torch.tensor(a["four_strict"])[rows, :2].unbind(1)
            legal = torch.arange(9) < torch.tensor(a["valid"])[rows, None]
            self.assertEqual(q["available"], int((cap & legal).any(1).sum()))
            choices = torch.tensor(a["choice"])[rows]
            order, menu = (torch.tensor(a[k])[rows] for k in ("order", "menu"))
            self.assertEqual(q["n"], len(cap))
            self.assertEqual(len(q["routes"]), 10)
            self.assertTrue(torch.equal(choices, order[:, :, 0]))
            for g, (route, miss) in enumerate(zip(q["routes"], q["missed"], strict=True)):
                pick = choices[:, g]
                ids = pick[:, None] if g < 2 else menu
                worked = cap[torch.arange(len(cap)), pick]
                wins = cap.gather(1, ids).sum(1)
                fields = dict(picked=worked, coverage=wins > 0, saved=worked & ~cap[:, 0],
                              spoiled=~worked & cap[:, 0], changed=pick != 0, unique=wins == 1,
                              alone=worked & (wins == 1), shared=(normal & cap).gather(1, ids).any(1))
                self.assertEqual(route["net"], int(worked.sum()-cap[:, 0].sum()))
                for key, flag in fields.items():
                    self.assertEqual(route[key], int(flag.sum()), (g, key))
                lost = (wins > 0) & ~worked
                back = lost & (pick == 0)
                # 当0号第一时，第二名是最高分备选，可能不是名单第一个非零槽位。
                first = cap[torch.arange(len(cap)), order[:, g, 1]]
                expected = (lost, back, back & first, back & ~first, lost & ~back)
                for key, flag in zip(("miss", "returned", "first", "lower", "wrong"), expected, strict=True):
                    self.assertEqual(miss[key], int(flag.sum()), (g, key))

    def test_stopping_never_changes_the_winner(self):
        for a, q in self.records:
            c = torch.tensor(a["choice"])
            self.assertTrue(torch.equal(c[:, 6::2], c[:, 7::2]))
            allowed = torch.tensor(a["menu"])
            self.assertTrue((allowed.sort(1).values.diff(dim=1) > 0).all())
            self.assertTrue(((allowed >= 0) & (allowed < torch.tensor(a["valid"])[:, None])).all())
            order = torch.tensor(a["order"])
            scores = torch.tensor(a["scores"])
            self.assertTrue(torch.equal(order, scores.argsort(dim=2, descending=True, stable=True)))
            self.assertTrue((order[:, 2:, :4].sort(2).values == allowed[:, None].sort(2).values).all())
            panels = torch.tensor(a["panels"])
            self.assertEqual(panels.shape, (len(c), 4, 3))
            self.assertTrue(((panels >= -1) & (panels <= 2)).all())
            self.assertTrue((panels[:, ::2] >= 0).all())
            self.assertTrue((panels[:, :2] <= 0).all())
            stop = panels[:, 1::2]
            self.assertTrue(((stop == -1) | (stop == panels[:, ::2])).all())
            self.assertFalse(((stop[:, :, :-1] == -1) & (stop[:, :, 1:] != -1)).any())
            selected = torch.tensor(a["fault"]) == 1
            for plans, stat in zip(panels[selected].unbind(1), q["compute"], strict=True):
                counts = (plans != -1).sum(1)
                switched = sum(len(set(p)-{-1}) > 1 for p in plans.tolist())
                self.assertEqual(stat["hist"], counts.bincount(minlength=4).tolist())
                self.assertEqual(stat["rounds"], int(counts.sum()))
                self.assertEqual(stat["n"], len(plans))
                self.assertEqual(stat["stopped"], int((counts < 3).sum()))
                self.assertEqual(stat["switched"], switched)

    def test_execution_and_acceptance(self):
        for batch, (a, _) in zip(self.batches, self.records[:2], strict=True):
            for group in (*batch["stats"], batch["twin"], self.d["legacy"]):
                saved = group["audit"]
                c = torch.tensor(saved["choice"])
                self.assertTrue(torch.equal(c[:, 6::2], c[:, 7::2]))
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
        for step in clock["increments"]:
            i, j = step["source"], step["target"]
            seconds = float((times[:, j]-times[:, i]).sum())
            self.assertAlmostEqual(step["seconds"], seconds)
            check(step, seconds, int((b[:, j]-b[:, i]).sum()))


if __name__ == "__main__":
    unittest.main()
