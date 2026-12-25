"""第74课独立验收。固定和主动首推分别查表，逐局复算获准的对手、真实胜负和增耗。"""
import json
import unittest

import torch

import lesson74_eval as job
from lesson50_world import disturbance


ARMS = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0)


class Diagnostic(unittest.TestCase):
    def test_same_id_different_opening(self):
        # 主动与固定臂中同编号路线的结果不同，最后一题是非限幅干扰项。
        y = torch.zeros(5, 2, 2, 9, dtype=torch.bool)
        y[:, :, 0] = True
        for arm, winners in enumerate((([0], [6], [7], [], [0]), ([3], [1], [0, 1], [2], [0]))):
            for i, ids in enumerate(winners):
                y[i, arm, 1, ids] = True
        order = torch.arange(9).repeat(5, 11, 1)
        for i, j in enumerate((3, 1, 2, 1, 4)):
            order[i, 9, [0, j]] = torch.tensor([j, 0])
        strict = torch.stack([y[torch.arange(5), arm, :, order[:, g, 0]] for g, arm in enumerate(ARMS)], 2)
        allowed = torch.full((5, 11), 9)
        allowed[:, :2] = 1
        proof = torch.ones(5, 2, 9, dtype=torch.bool)
        proof[:2, 0, 0] = False
        action = torch.tensor([[[0., 0.], [1., 0.]]]).repeat(5, 1, 1)
        twin = dict(action=action, horizontal=torch.zeros(5, 2, 16), contact=torch.zeros(5, 2))
        d = dict(**twin, order=order, choice=order[:, :, 0], before=order[:, :2], allowed=allowed,
                 fault=torch.tensor([1, 1, 1, 1, 2]), strict=strict, anchor=torch.zeros(5, dtype=torch.long),
                 outcomes=y, proof=proof, probe=torch.zeros(5, 2, 5), location=torch.zeros(5, 2))
        q, repairs = job.diagnostic(d, twin)
        self.assertEqual(q["routes"][0]["coverage"], 1)
        self.assertEqual(q["routes"][5]["coverage"], 3)
        self.assertEqual(q["routes"][6]["changed"], 4)
        for k, v in dict(picked=2, second=1, deep=1, rankWins=2, rankLoss=1, saved=1, spoiled=0).items():
            self.assertEqual(q["routes"][9][k], v, k)
        self.assertEqual(repairs[9], dict(refuted=2, possible=2, reliable=2))


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not job.REPORT.is_file():
            raise unittest.SkipTest("尚无第74课实测报告")
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.batches = (cls.d, cls.d["confirm"])

    def test_holdout_and_previous_failures(self):
        seeds = self.d["seeds"]+self.d["confirm"]["seeds"]
        self.assertEqual(seeds, [74101, 74102, 74103, 74201, 74202, 74203])
        self.assertEqual(tuple(self.d["arms"]), ARMS)
        self.assertEqual(self.d["widths"], [0]*7+[2, 4, 9, 9])
        previous = json.loads(job.REPORT.with_name("lesson73.json").read_text("utf8"))
        held = {*seeds, *self.d["oldSeeds"], *previous["seeds"], *previous["confirm"]["seeds"]}
        self.assertTrue(held.isdisjoint(self.d["trainSeeds"]))
        for k in ("hit", "kind", "strict"):
            actual = torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :4]
            old = torch.tensor(previous["legacy"]["audit"][k])[:, 0, [0, 1, 9, 7]]
            self.assertTrue(torch.equal(actual, old))
        h = self.d["history"]
        rows, won, missing = h["audit"], [], []
        for b in (previous, previous["confirm"]):
            self.assertTrue(set(seeds).isdisjoint(b["seeds"]))
            a = b["stats"][4]["audit"]
            # 旧课只在当时有权选择的路线里计算漏选，不能把未获准的外援也算进去。
            for i, fault in enumerate(a["fault"]):
                if fault != 1:
                    continue
                cap = a["four_strict"][i][1]
                routes = range(a["valid"][i]) if a["expanded"][i][9] else a["menu"][i]
                row = len(won)
                self.assertEqual((rows["seed"][row], rows["row"][row]), (b["seeds"][i//128], i % 128))
                ids = rows["choice"][row]
                self.assertEqual(ids[:4], [a["choice"][i][j] for j in (0, 1, 9, 7)])
                self.assertIn(ids[-1], routes)
                self.assertLess(ids[4], a["valid"][i])
                self.assertTrue(all(0 <= j < 9 for j in ids))
                won.append([cap[j] for j in ids])
                missing.append(not won[-1][2] and any(cap[j] for j in routes))
        self.assertEqual((len(won), sum(missing), h["missed"]), (256, 83, 83))
        self.assertEqual(rows["picked"], won)
        wins = torch.tensor(won)
        fixed = (torch.tensor(missing)[:, None] & wins).sum(0).tolist()
        spoiled = (wins[:, 2:3] & ~wins).sum(0).tolist()
        self.assertEqual(h["sameMenu"], dict(recovered=fixed[-1], spoiled=spoiled[-1]))
        for k, values in (("recovered", fixed), ("spoiled", spoiled), ("won", wins.sum(0).tolist())):
            self.assertEqual(h[k], values[:6]+[None]*4+[values[6]])

    def test_same_score_and_challenges(self):
        for batch in self.batches:
            a = batch["stats"][4]["audit"]
            order, choice, allowed = (torch.tensor(a[k]) for k in ("order", "choice", "allowed"))
            self.assertEqual(order.shape, (384, 11, 9))
            self.assertTrue(torch.equal(choice, order[:, :, 0]))
            self.assertTrue((order.sort(2).values == torch.arange(9)).all())
            self.assertTrue((allowed[:, :2] == 1).all())
            self.assertTrue((allowed[:, 3] == allowed[:, 4]).all())
            self.assertTrue((allowed[:, 5:] == 9).all())
            self.assertTrue(((allowed[:, 3] == 8) | (allowed[:, 3] == 9)).all())
            short = allowed[:, 2] == 4
            self.assertTrue((allowed[~short, 2] == allowed[~short, 3]).all())
            self.assertTrue(torch.equal(order[short, 2, :4].sort(1).values,
                                        torch.tensor(a["menu"])[short].sort(1).values))
            for g in (2, 3, 4):
                full = allowed[:, g] > 4
                legal = allowed[full, g:g+1]
                self.assertTrue(((order[full, g] < legal) == (torch.arange(9) < legal)).all())
            self.assertTrue(torch.equal(order[:, :4], torch.tensor(a["oldScores"]).argsort(
                dim=2, descending=True, stable=True)))
            values, p = (torch.tensor(a[k]) for k in ("values", "probability"))
            self.assertTrue(((values >= 0) & (values <= 1)).all())
            self.assertTrue((values[..., 2] <= values[..., :2].amin(-1)).all())
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            self.assertTrue((p.sum(-1) <= 1.000001).all())
            weights = torch.tensor([.6, .25, .15])
            self.assertEqual(self.d["weights"], [.6, .25, .15])
            score = (values*weights).sum(-1)
            net = ((p[..., 0]-p[..., 1])*weights).sum(-1)
            torch.testing.assert_close(score, torch.tensor(a["raw"]))
            torch.testing.assert_close(net, torch.tensor(a["net"]))
            # 同分先看实际动作，按等待帧、水平与垂直推力依次升序。
            actions = torch.tensor(a["pool"])/torch.tensor([1.4, 1.4, 16.])

            def rank(points, commands):
                return sorted(range(9), key=lambda j: (-points[j], commands[j][2], *commands[j][:2]))

            pairs = zip(score.flatten(0, 1).tolist(), actions.flatten(0, 1).tolist(), strict=True)
            before = torch.tensor([rank(s, cmd) for s, cmd in pairs]).view(len(order), 2, 9)
            self.assertTrue(torch.equal(before, torch.tensor(a["before"])))
            self.assertTrue(torch.equal(order[:, 5:7], before))
            limited = score[:, 0].masked_fill(torch.arange(9) >= allowed[:, 4:5], -1.)
            fixed = [rank(s, cmd) for s, cmd in zip(limited.tolist(), actions[:, 0].tolist(), strict=True)]
            self.assertEqual(order[:, 4].tolist(), fixed)
            # 只比较获准的挑战者。分数相同保留靠前者，超过门槛才与原第一互换。
            for g, arm, width in ((7, 1, 2), (8, 1, 4), (9, 1, 9), (10, 0, 9)):
                for row, (original, gains) in enumerate(zip(before[:, arm].tolist(), net[:, arm].tolist())):
                    j = max(range(width-1), key=gains.__getitem__)
                    if gains[j] > self.d["margin"]:
                        original[0], original[j+1] = original[j+1], original[0]
                    self.assertEqual(order[row, g].tolist(), original, (row, g))

    def test_deep_winners_and_rank_changes(self):
        for batch in self.batches:
            a, q = batch["stats"][4]["audit"], batch["diagnosis"]
            ix = [i for i, f in enumerate(a["fault"]) if f == 1]
            self.assertEqual((q["n"], len(ix), len(q["routes"])), (128, 128, 11))
            for g, arm in enumerate(ARMS):
                route = q["routes"][g]
                fields = dict.fromkeys(("picked", "coverage", "second", "deep", "changed", "saved", "spoiled",
                                       "swaps", "rankWins", "rankLoss"), 0)
                for i in ix:
                    cap = a["outcomes"][i][arm][1]
                    ids = a["order"][i][g][:a["allowed"][i][g]]
                    outcomes = [cap[j] for j in ids]
                    won, old = outcomes[0], a["outcomes"][i][0][1][0]
                    former = a["before"][i][arm][0] if g >= 7 else ids[0]
                    fields["picked"] += won
                    fields["coverage"] += any(outcomes)
                    fields["second"] += not won and any(outcomes[1:2])
                    fields["deep"] += not any(outcomes[:2]) and any(outcomes[2:])
                    fields["changed"] += ids[0] != 0 or a["action"][i][arm] != a["action"][i][0]
                    fields["saved"] += won and not old
                    fields["spoiled"] += old and not won
                    fields["swaps"] += ids[0] != former
                    fields["rankWins"] += won and not cap[former]
                    fields["rankLoss"] += not won and cap[former]
                for key, expected in fields.items():
                    self.assertEqual(route[key], expected, (g, key))

    def test_paired_openings(self):
        for batch in self.batches:
            q, twin, a = batch["diagnosis"], batch["twin"]["audit"], batch["stats"][4]["audit"]
            for group in (*batch["stats"], batch["twin"]):
                self.assertEqual(group["audit"]["action"], a["action"])
            action = torch.tensor(a["action"])
            self.assertEqual(action.shape, (384, 2, 2))
            self.assertTrue((action.norm(dim=-1) <= 1.40001).all())
            self.assertEqual(q["pairN"], 384)
            self.assertEqual(q["changedFirst"], int((action[:, 0] != action[:, 1]).any(1).sum()))
            x = torch.tensor(a["horizontal"])-torch.tensor(twin["horizontal"])
            fixed, active = (x.abs() > .001).any(2).unbind(1)
            self.assertEqual(q["fixedSplit"], int(fixed.sum()))
            self.assertEqual(q["activeSplit"], int(active.sum()))
            self.assertEqual(q["newSplit"], int((active & ~fixed).sum()))
            self.assertEqual(q["lostSplit"], int((fixed & ~active).sum()))
            contact = torch.tensor(a["contact"]) != torch.tensor(twin["contact"])
            self.assertEqual(q["contactSplit"], contact.sum(0).tolist())
            self.assertEqual(q["located"], torch.tensor(a["location"]).sum(0).tolist())
            torch.testing.assert_close(torch.tensor(q["predicted"]), torch.tensor(a["probe"])[:, :, 0].mean(0))

    def test_execution_and_acceptance(self):
        for batch in self.batches:
            fault = torch.cat([disturbance(job.N, seed)[0] for seed in batch["seeds"]])
            self.assertEqual(fault.bincount().tolist(), [0, 128, 128, 128])
            for group in (*batch["stats"], batch["twin"], self.d["legacy"]):
                a = group["audit"]
                self.assertEqual(len(group["rows"]), 11)
                strict, hit, kind = (torch.tensor(a[k]) for k in ("strict", "hit", "kind"))
                self.assertEqual(strict.shape, (384, 2, 11))
                if group is not self.d["legacy"]:
                    self.assertTrue(torch.equal(torch.tensor(a["fault"]), fault))
                for g, row in enumerate(group["rows"]):
                    self.assertEqual(row["loss45"], int((strict[:, 0, 0] & ~strict[:, 0, g]).sum()))
                    for f, result in enumerate((row["clean"], *row["byFault"])):
                        branch = int(f != 0)
                        ix = (torch.tensor(a["fault"]) == f) if f else slice(None)
                        self.assertEqual(result["n"], len(strict[ix]))
                        self.assertEqual(result["strict"], int(strict[ix, branch, g].sum()))
                        self.assertEqual(result["hits"], int(hit[ix, branch, g].sum()))
                        self.assertEqual(result["paused"], int((kind[ix, branch, g] == 4).sum()))

    def test_arm_outcomes_and_reliable_repairs(self):
        for batch in self.batches:
            group = batch["stats"][4]
            a = group["audit"]
            outcomes, strict, order, proof = (torch.tensor(a[k]) for k in ("outcomes", "strict", "order", "proof"))
            self.assertEqual(outcomes.shape, (384, 2, 2, 9))
            n = torch.arange(len(outcomes))
            anchor, selected = torch.tensor(a["anchor"]), torch.tensor(a["fault"]) == 1
            refuted = outcomes[n, 0, 0, anchor] & ~proof[n, 0, anchor]
            for g, arm in enumerate(ARMS):
                normal, cap = outcomes[:, arm].unbind(1)
                first = order[:, g, 0]
                self.assertTrue(torch.equal(normal[n, first], strict[:, 0, g]))
                self.assertTrue(torch.equal(cap[n, first][selected], strict[selected, 1, g]))
                for key, wins, ix in (("clean", normal, slice(None)), ("limited", cap, selected)):
                    row = group["rows"][g]
                    result = row["clean"] if key == "clean" else row["byFault"][0]
                    ranks = wins[ix].gather(1, order[ix, g, :3]).sum(0).tolist()
                    self.assertEqual(result["top"], [ranks[0], None, None] if g < 2 else ranks)
                repair = batch["repair"][g]
                reliable = refuted[:, None] & normal & proof[:, arm] & cap
                self.assertEqual(repair["refuted"], int(refuted.sum()))
                self.assertEqual(repair["reliable"], int(reliable[n, first].sum()))
                mask = torch.arange(9) < torch.tensor(a["allowed"])[:, g:g+1]
                possible = reliable.gather(1, order[:, g]) & mask
                self.assertEqual(repair["possible"], int(possible.any(1).sum()))

    def test_incremental_time(self):
        timing = self.d["timing"]
        self.assertEqual(timing["n"], 4608)
        self.assertGreater(timing["train"], 0.)
        self.assertEqual([c["seed"] for c in timing["batches"]], list(job.TEST+job.CHECK))
        elapsed = torch.tensor([b["repeats"] for b in timing["batches"]], dtype=torch.float64)
        self.assertEqual(elapsed.shape, (6, 3, 11))
        parts = torch.tensor([[p[4:] for p in c["parts"]] for c in timing["batches"]], dtype=torch.float64)
        self.assertEqual(parts.shape, (6, 3, 7, 3))
        self.assertTrue((parts >= 0).all())
        torch.testing.assert_close(parts.sum(-1), elapsed[:, :, 4:], rtol=0., atol=1e-9)
        median = elapsed.median(1).values
        self.assertEqual(median.tolist(), [c["seconds"] for c in timing["batches"]])
        self.assertEqual(len(timing["groups"]), 11)
        times = median.reshape(2, 3, 11).sum(1)
        b = torch.tensor([[r["byFault"][0]["strict"] for r in batch["stats"][4]["rows"]]
                          for batch in self.batches])

        def check(row, seconds, wins, key="seconds"):
            self.assertAlmostEqual(row[key], seconds)
            self.assertEqual(row["net"], wins)
            if seconds > 0:
                self.assertAlmostEqual(row["perSecond"], wins/seconds)
            else:
                self.assertIsNone(row["perSecond"])

        for row, t, w in zip(timing["rates"], (*times, times.sum(0)), (*b, b.sum(0)), strict=True):
            check(row, float(t[9]-t[5]), int(w[9]-w[5]))
        for g, row in enumerate(timing["groups"][4:], 4):
            self.assertAlmostEqual(row["seconds"], float(times[:, g].sum()))
            check(row, float((times[:, g]-times[:, 5]).sum()), int((b[:, g]-b[:, 5]).sum()), "delta")
        self.assertEqual([(s["source"], s["target"]) for s in timing["increments"]],
                         [(4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (6, 9), (10, 9)])
        for step in timing["increments"]:
            i, j = step["source"], step["target"]
            check(step, float((times[:, j]-times[:, i]).sum()), int((b[:, j]-b[:, i]).sum()))


if __name__ == "__main__":
    unittest.main()
