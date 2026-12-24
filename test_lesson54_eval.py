"""从实录逐局复算第54课八组选择、限幅分母、四条件诊断与反转。"""
from contextlib import closing
import json
import os
import unittest

import torch

import lesson54 as lab
import lesson54_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(lab.REPORT.read_text("utf8"))
        cls.m = json.loads(lab.NETWORK.read_text("utf8"))
        cls.batches = [(b, {k: torch.tensor(v) for k, v in b["stats"][4]["audit"].items()})
                       for b in (cls.d, cls.d["confirm"])]

    def test_legacy_and_split(self):
        groups = [self.d[key] for key in ("seeds", "oldSeeds", "trainSeeds", "calibrationSeeds")]
        groups.append(self.d["confirm"]["seeds"])
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(self.m["trainSeeds"], self.d["trainSeeds"])
        self.assertEqual(self.m["calibrationSeeds"], self.d["calibrationSeeds"])
        self.assertEqual(self.m["margin"], self.d["margin"])
        self.assertEqual(self.m["reversedPairs"], 241)
        old = json.loads((lab.RUNS/"lesson53.json").read_text("utf8"))["legacy"]["audit"]
        for k in ("strict", "hit", "kind"):
            for i, j in [(0, 0), (1, 5)]:
                self.assertEqual([z[0][j] for z in old[k]], [z[0][i] for z in self.d["legacy"]["audit"][k]])

    def test_reconstruct_decisions(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            self.assertEqual(job.evidence(d), b["calibration"])
            utility = .95*d["values"]+.05*d["goals"]
            torch.testing.assert_close(d["mean"], .5*utility[:, :, 0]+utility[:, :, 1:].sum(-1)/6)
            torch.testing.assert_close(d["robust"], torch.minimum(
                utility[:, :, 0], utility[:, :, 1])*.15 + .35*utility[:, :, 0]
                + .4*utility[:, :, 1] + .1*utility[:, :, 3])
            score = d["scores"]
            for i, key in [(2, "pooled"), (3, "mean"), (4, "robust"), (5, "robust"), (6, "robust")]:
                torch.testing.assert_close(score[:, i], d[key])
            guarded = d["robust"].clone()
            guarded[:, 0] += self.m["margin"]
            torch.testing.assert_close(score[:, 7], guarded)
            for group, allowed in enumerate(job.POOLS):
                ids = torch.tensor(allowed)
                order = ids[score[:, group, ids].argsort(dim=1, descending=True, stable=True)]
                self.assertTrue(torch.equal(order, d["order"][:, group, :len(ids)]))
                self.assertTrue(torch.equal(order[:, 0], d["choice"][:, group]))

    def test_four_outcomes(self):
        for b, d in self.batches:
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertEqual(d["fault"].tolist(), torch.cat([disturbance(job.N, s)[0] for s in b["seeds"]]).tolist())
            for scene in b["stats"]+[b["twin"]]:
                self.assertEqual(scene["audit"]["fault"], d["fault"].tolist())
            for k in ("strict", "hit"):
                full = d["four_"+k]
                self.assertTrue(torch.equal(full[:, 2], full[:, 2, :1].expand(-1, 9)))
                joined = torch.stack([full[:, 0], full[torch.arange(len(full)), d["fault"]]], 1)
                self.assertTrue(torch.equal(joined, d["all_"+k]))
                self.assertTrue(torch.equal(joined.gather(2, d["choice"][:, None].expand(-1, 2, -1)), d[k]))
            for key in ("values", "goals"):
                p = d[key]
                self.assertTrue(((p >= 0) & (p <= 1)).all())
                self.assertTrue(torch.equal(p[:, :, 2], p[:, :1, 2].expand(-1, 9)))

    def test_common_and_budget(self):
        for b, d in self.batches:
            a = d["pool"]
            self.assertTrue((a[..., :2].norm(dim=-1) <= 1.40001).all())
            t = a[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())
            cap = d["fault"] == 1
            normal, low = d["all_strict"][cap].unbind(1)
            for i, row in enumerate(b["stats"][4]["rows"]):
                ids = list(job.POOLS[i])
                joint = normal[:, ids] & low[:, ids]
                common = row["common"]
                self.assertEqual(row["byFault"][0]["available"], int(low[:, ids].any(1).sum()))
                self.assertEqual(common["possible"], int(joint.any(1).sum()))
                self.assertEqual(common["created"], int((joint.any(1) & ~joint[:, :7].any(1)).sum()))
                self.assertLessEqual(common["used"], common["created"])
                self.assertLessEqual(common["used"], row["added"])
                self.assertEqual(common["picked"], int(d["strict"][cap, :, i].all(1).sum()))

    def test_reversal_requires_both_signs(self):
        normal = torch.tensor([[True, False, False]])
        cap = torch.tensor([[False, True, False]])
        p = torch.tensor([[.9, .1, .3]])
        for q, expected in [(p, 0), (-p, 1), (torch.zeros_like(p), 0)]:
            self.assertEqual(job.reversals(normal, cap, p, q)["recovered"], expected)

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_changing_fault_keeps_proposals_and_scores(self):
        with closing(job.GPU()) as gpu:
            clean, cap = [lab.run_experiment(75, 4, [23, 11], f, gpu=gpu) for f in (0, 1)]
        for a, b in zip(clean["plays"], cap["plays"], strict=True):
            self.assertEqual(a["plan"]["order"], b["plan"]["order"])
            self.assertEqual(a["feedback"]["planned"], b["feedback"]["planned"])
            for x, y in zip(a["plan"]["choices"], b["plan"]["choices"], strict=True):
                for key in ("action", "at", "values", "goals", "score", "passed", "scored"):
                    self.assertEqual(x[key], y[key])
            self.assertEqual(len({x["passed"][2] for x in a["plan"]["choices"]}), 1)
        self.assertTrue(clean["plays"][6]["strict"])
        self.assertFalse(cap["plays"][6]["strict"])

    def test_lesson_replay(self):
        d = self.d
        params = {k: d[k] for k in ("seed", "world", "goal", "fault")}
        self.assertEqual(control_fields(list(params.items()), with_fault=True), params)
        with self.assertRaises(ValueError):
            control_fields(list(params.items())+[("ratio", .5)], with_fault=True)
        _, ratio, angle = disturbance(1, d["seed"], d["fault"])
        for i, play in enumerate(d["plays"]):
            self.assertEqual(play["frames"], 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            plan = play["plan"]
            self.assertEqual(sorted(plan["order"]), list(job.POOLS[i]))
            self.assertEqual(plan["choice"], plan["order"][0])
            c = plan["choices"][plan["choice"]]
            self.assertEqual(c["passed"][d["fault"]], play["strict"])
            self.assertEqual(c["scored"][d["fault"]], play["hit"])
            self.assertEqual(c["at"], play["steps"][1]["at"])
            actual = disturb(torch.tensor([c["action"]]), ratio, angle)
            torch.testing.assert_close(actual[0], torch.tensor(play["steps"][1]["action"]))


if __name__ == "__main__":
    unittest.main()
