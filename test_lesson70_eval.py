"""用第70课逐局记录复算名单覆盖、四路排名、等量改选和最终验收，不预设新策略一定胜出。"""
import json
import os
import unittest

import torch

import lesson70 as lab
import lesson70_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.previous = json.loads(job.REPORT.with_name("lesson69.json").read_text("utf8"))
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
        for key in ("fault", "four_strict", "proof", "valid", "pool", "choice", "proposal", "order"):
            before = torch.tensor(old[0][key]+old[1][key])
            if key == "choice":
                self.assertTrue(torch.equal(a["choice"][:, :3], before[:, [0, 1, 8]]))
            elif key == "proposal":
                self.assertTrue(torch.equal(a["oldProposal"], before))
            elif key == "order":
                self.assertTrue(torch.equal(a["oldFour"], before[:, 8, :4]))
            else:
                torch.testing.assert_close(a[key], before, atol=1e-5, rtol=0.)
        # 重放历史题，仅锁定旧策略的事实，不预设本课能达到什么水平。
        for b, ceilings in zip(old, ((46, 71, 87), (55, 70, 90)), strict=True):
            passed = torch.tensor(b["four_strict"])[:, 1]
            rows = torch.tensor(b["fault"]) == 1
            order = torch.tensor(b["order"])[:, 8]
            valid = torch.arange(9) < torch.tensor(b["valid"])[:, None]
            for k, expected in zip((2, 4), ceilings[:2], strict=True):
                self.assertEqual(int(passed[rows].gather(1, order[rows, :k]).any(1).sum()), expected)
            self.assertEqual(int((passed & valid)[rows].any(1).sum()), ceilings[2])

    def test_route_sets_and_conditional_ranks(self):
        weights = torch.tensor(self.d["weights"])
        fee = self.d["calibration"]["fee"]
        self.assertEqual(weights.shape, (6,))
        self.assertTrue((weights >= 0).all())
        self.assertAlmostEqual(float(weights.sum()), 1., places=6)
        for a, _ in self.records:
            choice, scores, order = a["choice"], a["scores"], a["order"]
            four, old = a["four"], a["oldFour"]
            self.assertEqual(choice.shape[1], 9)
            self.assertTrue(((a["valid"] == 8) | (a["valid"] == 9)).all())
            self.assertTrue(torch.equal(a["valid"], a["counts"][:, 8]))
            self.assertTrue(torch.equal(choice[:, 0], torch.zeros_like(choice[:, 0])))
            self.assertTrue(torch.equal(choice[:, 2], a["oldPick"]))
            self.assertTrue(torch.equal(old[:, 0], a["oldPick"]))
            self.assertTrue(torch.equal(four[:, 1], a["oldProposal"]))
            self.assertTrue((four[:, 0] == 0).all())
            self.assertTrue(torch.equal(four[:, :2], old[:, :2].sort(1).values))
            for ids in (four, old):
                self.assertEqual(ids.shape, (len(choice), 4))
                self.assertTrue(((ids >= 0) & (ids < a["valid"][:, None])).all())
                self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
            self.assertTrue(((choice >= 0) & (choice < a["counts"])).all())
            self.assertTrue(torch.equal(choice, order[:, :, 0]))
            self.assertTrue(torch.equal(order, scores.argsort(dim=2, descending=True, stable=True)))
            n = torch.arange(len(choice))[:, None]
            for i, ids in enumerate((four[:, :2], old, four, four, four, four), 3):
                with self.subTest(group=i):
                    if i <= 5:
                        pred = a["point"][n, ids]
                    else:
                        pred = a["joint" if i == 6 else "key"]
                    self.assertEqual(pred.shape, (*ids.shape, 6))
                    self.assertTrue(((pred >= 0) & (pred <= 1)).all())
                    # 重新按原路线编号还原全池，不能按槽位编号破同分。
                    value = (pred*weights).sum(2)
                    expected = torch.full_like(scores[:, i], -10.)
                    expected[n, ids] = value
                    if i == 8:
                        expected[:, 0] += fee
                    torch.testing.assert_close(scores[:, i], expected, atol=1e-6, rtol=0.)
            margin = scores[:, 7, 1:].amax(1)-scores[:, 7, 0]
            torch.testing.assert_close(a["margin"], margin)
            self.assertTrue(torch.equal(choice[:, 8], torch.where(margin > fee, choice[:, 7], 0)))

    def test_coverage_and_actual_winners(self):
        for audit, q in self.records:
            a = {k: v[audit["fault"] == 1] for k, v in audit.items()}
            normal, cap = a["four_strict"][:, :2].unbind(1)
            c, four = a["choice"], a["four"]
            n = torch.arange(len(c))
            self.assertEqual(q["n"], len(c))
            menus = (c[:, :1], c[:, 1:2], four[:, :2], four[:, :2], a["oldFour"], four, four, four, four)
            for i, (ids, row) in enumerate(zip(menus, q["routes"], strict=True)):
                won = cap[n, c[:, i]]
                saved, spoiled = ~cap[:, 0] & won, cap[:, 0] & ~won
                clean, limited = normal.gather(1, ids), cap.gather(1, ids)
                single = limited.sum(1) == 1
                shared = (limited & clean).any(1)
                conflict = limited.any(1) & clean.any(1) & ~shared
                # 强度接近但方向相反的推力，不能按同一动作处理。
                cmds = a["pool"][n[:, None], ids]
                j, k = torch.triu_indices(ids.size(1), ids.size(1), offset=1)
                delta = cmds[:, j]-cmds[:, k]
                near = ((delta[..., 2] == 0) & (delta[..., :2].norm(dim=2) < .1)).any(1)
                expected = dict(changed=c[:, i] != 0, picked=won, saved=saved, spoiled=spoiled,
                                coverage=limited.any(1), unique=single, alone=single & won,
                                normal=clean.any(1), shared=shared, conflict=conflict, near=near)
                for key, flags in expected.items():
                    self.assertEqual(row[key], int(flags.sum()), (i, key))
                self.assertEqual(row["net"], int(won.sum()-cap[:, 0].sum()))

    def test_equal_switch_budget(self):
        for a, q in self.records:
            cap = a["four_strict"][:, 1]
            old = cap[:, 0]
            for i, row in zip((5, 6, 7), q["matched"], strict=True):
                score = a["scores"][:, i]
                best = score[:, 1:].argmax(1)+1
                n = torch.arange(len(old))
                advantage = score[n, best]-score[:, 0]
                selected = torch.zeros_like(old)
                # 每批独立使用第8组在正式限幅题的真实改选次数，允许次数为零。
                for batch in n.split(3*job.N):
                    ids = batch[a["fault"][batch] == 1]
                    count = int((a["choice"][ids, 8] != 0).sum())
                    ranked = sorted(ids.tolist(), key=lambda j: -float(advantage[j]))
                    if count:
                        selected[ranked[:count]] = True
                won = torch.where(selected, cap[n, best], old)
                self.assertEqual(row["used"], int(selected.sum()))
                self.assertEqual(row["picked"], int(won[a["fault"] == 1].sum()))
                self.assertEqual(row["saved"], int((~old & won).sum()))
                self.assertEqual(row["spoiled"], int((old & ~won).sum()))
                if i == 7:
                    self.assertTrue(torch.equal(selected, (a["fault"] == 1) & (a["choice"][:, 8] != 0)))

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
                count = 1 if i == 0 else 2 if i in (2, 3) else 3
                self.assertEqual(limited["top"][:count], top[:count])
                self.assertEqual(batch["repair"][i]["refuted"], int(bad.sum()))
                self.assertEqual(batch["repair"][i]["reliable"], int(reliable[n, a["choice"][:, i]].sum()))
            moves = a["pool"]
            self.assertTrue((moves[..., :2].norm(dim=-1) <= 1.40001).all())
            t = moves[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())

    def test_paired_rounds_and_equal_search(self):
        more = self.d["extraChecks"]
        self.assertEqual(more["trainSeeds"], list(job.prior.TRAIN))
        source = json.loads(job.NETWORK.read_text("utf8"))["evidence"]
        q = {k: torch.tensor(v) for k, v in more["trials"].items()}
        self.assertEqual(q["labels"].shape, (768, 4, 4))
        self.assertTrue(torch.equal(q["ids"], torch.tensor(source["ids"][:768])))
        self.assertTrue(torch.equal(q["labels"][:, :, 0], torch.tensor(source["y"][:768])[:, :, 1]))
        for i, seed in enumerate(more["trainSeeds"]):
            row = q["ratios"][128*i:128*(i+1)]
            torch.testing.assert_close(row[:, 0], disturbance(128, seed, 1)[1])
            self.assertTrue(((row >= .35) & (row <= .7)).all())
        for (a, _), b in zip(self.records[:2], more["batches"], strict=True):
            for trial in b["trials"]:
                self.assertTrue((torch.tensor(trial["pick"])[:, None] == a["four"]).any(1).all())
                p = torch.tensor(trial["cap"])
                self.assertTrue(((p >= 0) & (p <= 1)).all())
            local, full = torch.tensor(b["local"]), torch.tensor(b["full"])
            mask = a["fault"] == 1
            y = a["four_strict"][:, 1]
            before = y.gather(1, local)[mask]
            for key in ("random", "initial", "final"):
                row = b["budgets"][key]
                ids = torch.where(mask)[0]
                order = torch.tensor(b["priorities"][key])[ids].argsort(descending=True, stable=True)
                self.assertEqual(row["rows"], ids[order[:b["opened"]]].tolist())
                route = local.clone()
                route[row["rows"]] = full[row["rows"]]
                if key == "final":
                    self.assertTrue(torch.equal(route[mask], a["choice"][mask, 7:9]))
                after = y.gather(1, route)[mask]
                self.assertEqual(after.sum(0).tolist(), row["wins"])
                self.assertEqual((after & ~before).sum(0).tolist(), row["saved"])
                self.assertEqual((before & ~after).sum(0).tolist(), row["lost"])

    def test_incremental_cost(self):
        clock = self.d["timing"]
        self.assertEqual(clock["n"], 4608)
        self.assertGreater(clock["train"], 0)
        self.assertEqual([b["seed"] for b in clock["batches"]], list(job.TEST+job.CHECK))
        for b in clock["batches"]:
            self.assertEqual(len(b["repeats"]), 3)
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
            self.assertEqual(plan["weights"], d["weights"])
            self.assertAlmostEqual(plan["fee"], d["calibration"]["fee"])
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
            for k in ("choice", "order", "valid", "oldFour", "four", "oldProposal", "oldPick"):
                self.assertEqual(p["plan"][k], q["plan"][k])
            for k in ("weights", "point", "joint", "key", "margin", "fee"):
                torch.testing.assert_close(torch.tensor(p["plan"][k]), torch.tensor(q["plan"][k]))
            for a, b in zip(p["plan"]["choices"], q["plan"]["choices"], strict=True):
                for k in ("action", "at", "proof", "passed", "scored"):
                    self.assertEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
