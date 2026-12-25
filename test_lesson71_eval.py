"""用第71课逐局记录复算覆盖、保护、等量预算和最终验收，不预设新策略一定胜出。"""
import json
import os
import unittest

import torch

import lesson71 as lab
import lesson71_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.previous = json.loads(job.REPORT.with_name("lesson70.json").read_text("utf8"))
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
        a, _ = self.records[-1]
        for key in ("four", "fault", "four_strict", "proof", "valid", "pool", "anchor", "choice"):
            before = torch.tensor(old[0][key]+old[1][key])
            if key == "choice":
                self.assertTrue(torch.equal(a[key][:, :4], before[:, [0, 1, 8, 7]]))
            else:
                torch.testing.assert_close(a[key], before, atol=1e-5, rtol=0.)
        # 只锁定第70课已发表的旧题，不把新题结果写成验收断言。
        for b, expected in zip(old, ((71, 67, 54, 16, 5), (66, 65, 49, 6, 1)), strict=True):
            selected = torch.tensor(b["fault"]) == 1
            y = torch.tensor(b["four_strict"])[selected, 1]
            before, after = y.gather(1, torch.tensor(b["choice"])[selected, 7:9]).unbind(1)
            top = torch.tensor(b["scores"])[selected, 7, 1:].argmax(1)+1
            pair = y[:, 0] | y[torch.arange(len(y)), top]
            original, four = [y.gather(1, torch.tensor(b[k])[selected]).any(1) for k in ("oldFour", "four")]
            facts = (original, four, pair, before & ~after, ~before & after)
            self.assertEqual(tuple(int(flag.sum()) for flag in facts), expected)

    def test_legal_routes_and_individual_review(self):
        rule = self.d["calibration"]
        self.assertLessEqual(rule["lost"], .09*rule["wins"])
        for a, _ in self.records:
            c, order, scores = a["choice"], a["order"], a["scores"]
            four, menu = a["four"], a["menu"]
            self.assertEqual(c.shape[1], 10)
            self.assertTrue((c[:, 0] == 0).all())
            self.assertTrue(torch.equal(c, order[:, :, 0]))
            self.assertTrue(torch.equal(order, scores.argsort(dim=2, descending=True, stable=True)))
            self.assertTrue(((a["valid"] == 8) | (a["valid"] == 9)).all())
            self.assertTrue(((c >= 0) & (c < a["counts"])).all())
            self.assertTrue(torch.equal(menu[:, :2], four[:, :2]))
            for ids in (four, menu):
                self.assertEqual(ids.shape, (len(c), 4))
                self.assertTrue((ids[:, 0] == 0).all())
                self.assertTrue(((ids >= 0) & (ids < a["valid"][:, None])).all())
                self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
            for i in range(2, 10):
                choices = four if i < 4 else menu
                self.assertTrue((c[:, i, None] == choices).any(1).all())
            for k in (2, 3):
                eligible = (torch.arange(9) < a["valid"][:, None]).scatter(1, menu[:, :k], False)
                gain = a["gain"][:, k-2]
                self.assertTrue(((gain >= 0) & (gain <= 1)).all())
                pick = gain.masked_fill(~eligible, -1.).argmax(1)
                self.assertTrue(torch.equal(menu[:, k], pick))
            weights = torch.tensor(self.previous["weights"])
            for i, ids, name in ((3, four, "key"), (4, menu, "learned")):
                raw = (a[name]*weights).sum(2)
                expected = torch.full_like(scores[:, i], -10.).scatter(1, ids, raw)
                torch.testing.assert_close(scores[:, i], expected, atol=1e-6, rtol=0.)
            first = scores[:, 4, 1:].argmax(1)+1
            self.assertTrue(torch.equal(first, a["champion"]))
            p = a["risk"]
            self.assertEqual(p.shape, (len(c), 4, 6))
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertTrue((p[:, 0] == 0).all())
            self.assertTrue((a["net"][:, 0] == 0).all())
            gain_cap, loss_cap, gain_normal, loss_normal, gain_joint, loss_joint = p.unbind(2)
            self.assertTrue((p[:, :, ::2]+p[:, :, 1::2] <= 1.+1e-6).all())
            net = (gain_cap-loss_cap+.35*(gain_joint-loss_joint)+.45*gain_normal
                   -rule["penalty"]*loss_normal-rule["fee"])
            net[:, 0] = 0.
            torch.testing.assert_close(a["net"], net, atol=1e-6, rtol=0.)
            expected = torch.full_like(scores[:, 6], -10.).scatter(1, menu, net)
            torch.testing.assert_close(scores[:, 6], expected, atol=1e-6, rtol=0.)
            n = torch.arange(len(c))
            first_passes = scores[n, 6, first] > 0
            self.assertTrue(torch.equal(c[:, 5], torch.where(first_passes, first, 0)))
            for i in (7, 8, 9):
                proposed = net.clone()
                for slot in (1, 2, 3):
                    use = a["slots"][:, i-7] == slot
                    summed = (a["diff"][:, i-7]*use).sum(1)
                    proposed[:, slot] += .25*summed/(2+use.sum(1))
                adjusted = torch.full_like(expected, -10.).scatter(1, menu, proposed)
                torch.testing.assert_close(scores[:, i], adjusted, atol=1e-6, rtol=0.)

    def test_equal_trial_budgets_and_paired_differences(self):
        for a, _ in self.records:
            draws, diff = a["draws"], a["diff"]
            slots, budget = a["slots"], a["budget"]
            self.assertEqual(draws.shape, (len(slots), 9))
            self.assertTrue(((draws >= .35) & (draws <= .7)).all())
            self.assertEqual(slots.shape, (len(draws), 3, 9))
            self.assertEqual(slots.shape, diff.shape)
            self.assertTrue(torch.isfinite(diff).all())
            self.assertTrue(((slots >= 1) & (slots <= 3)).all())
            self.assertTrue((slots[:, :, :3] == torch.arange(1, 4)).all())
            self.assertTrue((slots[:, 0] == torch.arange(1, 4).repeat(3)).all())
            offsets = (draws.sort(1).values-.35)*9/.35-torch.arange(9)
            self.assertTrue(((offsets >= -1e-5) & (offsets <= 1.+1e-5)).all())
            # 同一轮0号和所选备选成对执行。三条都至少试一次，后六次才允许重新分配。
            counts = (slots[..., None] == torch.arange(1, 4)).sum(2)
            self.assertTrue((counts[:, 0] == 3).all())
            self.assertTrue((budget[:, :, 0] == 9).all())
            self.assertTrue(torch.equal(counts, budget[:, :, 1:]))
            for i, j in ((0, 1), (0, 2), (1, 2)):
                same = slots[:, i] == slots[:, j]
                torch.testing.assert_close(diff[:, i][same], diff[:, j][same], rtol=0., atol=1e-5)

    def test_adaptive_policy_uses_only_previous_trials(self):
        # 第 k 次试验前只允许读取更早的结果。用每条路线的历史观测逐次重算分配。
        for a, _ in self.records:
            slots, diffs = a["slots"][:, 2], a["diff"][:, 2]
            self.assertTrue((slots[:, :3] == torch.arange(1, 4)).all())
            gain, loss = a["risk"][:, 1:, :2].unbind(2)
            uncertainty = (gain+loss-(gain-loss).square()).clamp_min(0).sqrt()
            for k in range(3, 9):
                use = slots[:, :k, None] == torch.arange(1, 4)
                count = use.sum(1).float()
                # 按原顺序累加浮点数，尤其要避免几乎同分时改变试验顺序。
                index = slots[:, :k]-1
                values = diffs[:, :k]
                total = torch.zeros_like(count).scatter_add_(1, index, values)
                square = torch.zeros_like(count).scatter_add_(1, index, values.square())
                sd = (square/count-(total/count).square()).clamp_min(0).sqrt()
                score = a["net"].clone()
                score[:, 1:] += .25*total/(count+2)
                best, runner_up = score.topk(2, dim=1).values.unbind(1)
                other = torch.where(score[:, 1:] == best[:, None], runner_up[:, None], best[:, None])
                gap = (score[:, 1:]-other).abs()
                priority = (.05+sd+.25*uncertainty)/((count+1).sqrt()*(.025+gap))
                self.assertTrue(torch.equal(priority.argmax(1)+1, slots[:, k]), k)

    def test_coverage_and_old_guard(self):
        for a, q in self.records:
            ids = torch.where(a["fault"] == 1)[0]
            normal, cap = a["four_strict"][ids, :2].unbind(1)
            c, four, menu = a["choice"][ids], a["four"][ids], a["menu"][ids]
            self.assertEqual(q["n"], len(c))
            won = cap.gather(1, c)
            available = (cap & (torch.arange(9) < a["valid"][ids, None])).any(1)
            before, after = cap.gather(1, four).any(1), cap.gather(1, menu).any(1)
            self.assertEqual(q["available"], int(available.sum()))
            self.assertEqual(q["added"], int((~before & after).sum()))
            self.assertEqual(q["removed"], int((before & ~after).sum()))
            blocked, protected = won[:, 3] & ~won[:, 2], won[:, 2] & ~won[:, 3]
            self.assertEqual(q["blocked"], int(blocked.sum()))
            self.assertEqual(q["protected"], int(protected.sum()))
            self.assertEqual(q["rescued"], int((blocked & won[:, 9]).sum()))
            self.assertEqual(q["regressed"], int((protected & ~won[:, 9]).sum()))
            first = a["scores"][ids, 4, 1:].argmax(1)+1
            pair = torch.stack([torch.zeros_like(first), first], 1)
            menus = (c[:, :1], c[:, 1:2], four, four, menu, pair, menu, menu, menu, menu)
            for i, (choices, row) in enumerate(zip(menus, q["routes"], strict=True)):
                hit = won[:, i]
                saved, spoiled = ~cap[:, 0] & hit, cap[:, 0] & ~hit
                clean, limited = normal.gather(1, choices), cap.gather(1, choices)
                single = limited.sum(1) == 1
                shared = (limited & clean).any(1)
                conflict = limited.any(1) & clean.any(1) & ~shared
                commands = a["pool"][ids[:, None], choices]
                j, k = torch.triu_indices(choices.size(1), choices.size(1), offset=1)
                delta = commands[:, j]-commands[:, k]
                near = ((delta[..., 2] == 0) & (delta[..., :2].norm(dim=2) < .1)).any(1)
                expected = dict(changed=c[:, i] != 0, picked=hit, saved=saved, spoiled=spoiled,
                                coverage=limited.any(1), unique=single, alone=single & hit,
                                normal=clean.any(1), shared=shared, conflict=conflict, near=near)
                for key, flags in expected.items():
                    self.assertEqual(row[key], int(flags.sum()), (i, key))
                self.assertEqual(row["net"], int(hit.sum()-cap[:, 0].sum()))

    def test_equal_switch_budget(self):
        for a, q in self.records:
            cap = a["four_strict"][:, 1]
            old = cap[:, 0]
            for i, row in zip(range(5, 10), q["matched"], strict=True):
                score = a["scores"][:, i]
                best = score[:, 1:].argmax(1)+1
                n = torch.arange(len(old))
                advantage = score[n, best]-score[:, 0]
                selected = torch.zeros_like(old)
                # 每批独立使用第9组在正式限幅题的真实改选次数，允许次数为零。
                for batch in n.split(3*job.N):
                    ids = batch[a["fault"][batch] == 1]
                    count = int((a["choice"][ids, 9] != 0).sum())
                    ranked = sorted(ids.tolist(), key=lambda j: -float(advantage[j]))
                    if count:
                        selected[ranked[:count]] = True
                won = torch.where(selected, cap[n, best], old)
                self.assertEqual(row["used"], int(selected.sum()))
                self.assertEqual(row["picked"], int(won[a["fault"] == 1].sum()))
                self.assertEqual(row["saved"], int((~old & won).sum()))
                self.assertEqual(row["spoiled"], int((old & ~won).sum()))
                if i == 9:
                    self.assertTrue(torch.equal(selected, (a["fault"] == 1) & (a["choice"][:, 9] != 0)))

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
            disabled = a["four_strict"][:, 2]
            self.assertTrue((disabled == disabled[:, :1]).all())
            anchor = a["anchor"]
            bad = normal[n, anchor] & ~a["proof"][n, anchor]
            reliable = bad[:, None] & normal & a["proof"] & cap
            selected = a["fault"] == 1
            for i, row in enumerate(batch["stats"][4]["rows"]):
                limited = row["byFault"][0]
                top = cap[selected].gather(1, a["order"][selected, i, :3]).sum(0).tolist()
                self.assertEqual(limited["n"], 128)
                self.assertEqual(limited["strict"], top[0])
                width = 1 if i in (0, 1) else 2 if i == 5 else 3
                self.assertEqual(limited["top"], top[:width]+[None]*(3-width))
                self.assertEqual(batch["repair"][i]["refuted"], int(bad.sum()))
                self.assertEqual(batch["repair"][i]["reliable"], int(reliable[n, a["choice"][:, i]].sum()))
            moves = a["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_incremental_cost(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertGreater(clock["train"], 0)
        self.assertEqual([b["seed"] for b in clock["batches"]], list(job.TEST+job.CHECK))
        for b in clock["batches"]:
            self.assertEqual(len(b["repeats"]), 3)
            for trial in b["repeats"]:
                self.assertAlmostEqual(trial["total"], trial["common"]+trial["stress"])
                self.assertAlmostEqual(trial["final"], trial["base"]+trial["total"])
            middle = sorted(b["repeats"], key=lambda r: r["total"])[1]
            for key in ("total", "base", "final"):
                self.assertAlmostEqual(b[key], middle[key])
        for key in ("total", "base", "final", "n"):
            self.assertAlmostEqual(clock[key], sum(b[key] for b in clock["batches"]))
        rates = clock["rates"]
        self.assertAlmostEqual(rates[-1]["seconds"], clock["total"])
        self.assertAlmostEqual(rates[-1]["seconds"], rates[0]["seconds"]+rates[1]["seconds"])
        splits = ((self.d,), (self.d["confirm"],), self.batches)
        clocks = clock["batches"]
        for r, batches, rows in zip(rates, splits, (clocks[:3], clocks[3:], clocks), strict=True):
            for key in ("base", "final"):
                self.assertAlmostEqual(r[key], sum(b[key] for b in rows))
            self.assertAlmostEqual(r["seconds"], r["final"]-r["base"])
            wins = [sum(b["stats"][4]["rows"][i]["byFault"][0]["strict"] for b in batches) for i in (2, 9)]
            self.assertEqual(r["net"], wins[1]-wins[0])
            if r["seconds"] > 0:
                self.assertAlmostEqual(r["perSecond"], r["net"]/r["seconds"])
            else:
                self.assertIsNone(r["perSecond"])

        for i, row in zip((7, 8, 9), clock["controls"], strict=True):
            self.assertEqual(row["group"], i)
            wins = sum(q["routes"][i]["picked"]-q["routes"][2]["picked"] for _, q in self.records[:2])
            self.assertEqual(row["net"], wins)
            seconds = sum(sorted(m["controls"][i-7] for m in b["repeats"])[1] for b in clocks)
            self.assertAlmostEqual(row["seconds"], seconds)
            self.assertGreater(row["seconds"], 0.)
            self.assertAlmostEqual(row["perSecond"], wins/row["seconds"])

    def test_lesson_replay(self):
        d = self.d
        params = {k: d[k] for k in ("seed", "world", "goal", "fault")}
        self.assertEqual(control_fields(list(params.items()), with_fault=True), params)
        with self.assertRaises(ValueError):
            control_fields(list(params.items())+[("ratio", .5)], with_fault=True)
        _, ratio, angle = disturbance(1, d["seed"], d["fault"])
        self.assertEqual(len(d["plays"]), 10)
        for play in d["plays"]:
            self.assertEqual(play["frames"], 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            plan = play["plan"]
            self.assertEqual(plan["choice"], plan["order"][0])
            self.assertAlmostEqual(plan["penalty"], d["calibration"]["penalty"])
            self.assertAlmostEqual(plan["cost"], d["calibration"]["fee"])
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
            for k in ("choice", "order", "valid", "four", "menu", "slots", "budget"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for k in ("gain", "net", "risk", "draws", "diff"):
                torch.testing.assert_close(torch.tensor(p["plan"][k]), torch.tensor(q["plan"][k]))
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("action", "at", "proof", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
