"""第55课。逐局核对封存决策、共同解分母、干扰重放和事后反例。"""
import json
import os
import unittest

import torch

import lesson55 as lab
import lesson55_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(job.REPORT.read_text("utf8"))
        cls.m = json.loads(job.NETWORK.read_text("utf8"))
        cls.batches = [(b, {k: torch.tensor(v) for k, v in b["stats"][4]["audit"].items()})
                       for b in (cls.d, cls.d["confirm"])]

    def test_legacy_and_split(self):
        groups = [self.d[key] for key in ("seeds", "oldSeeds", "trainSeeds", "calibrationSeeds")]
        groups.append(self.d["confirm"]["seeds"])
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(self.m["trainSeeds"], self.d["trainSeeds"])
        self.assertEqual(self.m["calibrationSeeds"], self.d["calibrationSeeds"])
        self.assertEqual(self.m["margin"], self.d["margin"])
        self.assertTrue(set(job.HISTORY).isdisjoint(set().union(*groups)))
        old = json.loads(job.base.REPORT.read_text("utf8"))
        for k in ("strict", "hit", "kind"):
            ref = torch.tensor(old["legacy"]["audit"][k])[:, 0, [0, 6, 7]]
            self.assertTrue(torch.equal(ref, torch.tensor(self.d["legacy"]["audit"][k])[:, 0, :3]))
        prior = self.d["priorAudit"]
        both = torch.tensor(prior["both"])
        for i, row in enumerate(self.d["prior"]):
            self.assertEqual(row, job.common(both, torch.tensor(prior["choice"])[:, i]))
        self.assertEqual(self.d["prior"][1], dict(possible=99, picked=55, created=12, used=2))

    def test_reconstruct_decisions(self):
        for b, d in self.batches:
            self.assertEqual(job.summary(4, d)["rows"], b["stats"][4]["rows"])
            self.assertEqual(job.errors(d), b["calibration"])
            self.assertEqual(job.diagnose(d), b["diagnostics"])
            self.assertEqual(b["diagnostics"]["controls"]["joint"], b["stats"][4]["rows"][3]["common"])
            score = d["scores"]
            torch.testing.assert_close(d["net"], d["gain"]-d["loss"])
            torch.testing.assert_close(score[:, 3], .45*score[:, 1]+.55*d["joint"])
            torch.testing.assert_close(score[:, 4], .45*score[:, 1]+.275*(d["joint"]+d["joint"][:, :1]+d["net"]))
            for k in range(2):
                st = d["stress"][:, k]
                self.assertTrue(((st[..., 7] >= 0) & (st[..., 7] < 8)).all())
                safety = .20*st[..., 5]-.10*st[..., 2]
                torch.testing.assert_close(score[:, 5+k], score[:, 4]+safety-safety[:, :1])
                self.assertEqual(job.review(d, d["challenged"], k), b["reviews"][k])
                unchanged = d["choice"][:, 4] == d["choice"][:, 5+k]
                a, c = d["challenged"][unchanged, k].unbind(1)
                self.assertTrue(torch.equal(a, c))
            guarded = score[:, 6].clone()
            guarded[:, 0] += self.m["margin"]
            torch.testing.assert_close(score[:, 7], guarded)
            order = score.argsort(dim=2, descending=True, stable=True)
            self.assertTrue(torch.equal(order, d["order"]))
            self.assertTrue(torch.equal(order[:, :, 0], d["choice"]))

    def test_four_outcomes(self):
        for b, d in self.batches:
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertEqual(d["fault"].tolist(), torch.cat([disturbance(job.N, s)[0] for s in b["seeds"]]).tolist())
            for scene in b["stats"]+[b["twin"]]:
                self.assertEqual(scene["audit"]["fault"], d["fault"].tolist())
            for k in ("strict", "hit"):
                full = d["four_"+k]
                self.assertTrue(torch.equal(full[:, 2], full[:, 2, :1].expand(-1, 8)))
                joined = torch.stack([full[:, 0], full[torch.arange(len(full)), d["fault"]]], 1)
                self.assertTrue(torch.equal(joined, d["all_"+k]))
                self.assertTrue(torch.equal(joined.gather(2, d["choice"][:, None].expand(-1, 2, -1)), d[k]))

    def test_common_and_budget(self):
        for b, d in self.batches:
            a = d["pool"]
            self.assertTrue((a[..., :2].norm(dim=-1) <= 1.40001).all())
            t = a[..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())
            cap = d["fault"] == 1
            normal, low = d["all_strict"][cap].unbind(1)
            for i, row in enumerate(b["stats"][4]["rows"]):
                ids = list(range(8))
                joint = normal[:, ids] & low[:, ids]
                common = row["common"]
                self.assertEqual(row["byFault"][0]["available"], int(low[:, ids].any(1).sum()))
                self.assertEqual(common["possible"], int(joint.any(1).sum()))
                self.assertEqual(common["created"], int((joint.any(1) & ~joint[:, :7].any(1)).sum()))
                self.assertLessEqual(common["used"], common["created"])
                self.assertLessEqual(common["used"], row["added"])
                self.assertEqual(common["picked"], int(d["strict"][cap, :, i].all(1).sum()))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_changing_actual_fault_cannot_change_selection(self):
        clean = lab.interactive(119, 4, [6, 25], 0)
        self.assertEqual(clean["backend"], "OpenCL")
        self.assertEqual(self.d["fault"], 1)
        for a, b in zip(clean["plays"], self.d["plays"], strict=True):
            self.assertEqual(a["plan"]["order"], b["plan"]["order"])
            for j in job.IDS:
                x, y = a["plan"]["choices"][j], b["plan"]["choices"][j]
                for k in ("score", "joint", "net", "stress", "action", "at", "passed", "scored"):
                    self.assertEqual(x[k], y[k])
        self.assertTrue(self.d["plays"][3]["strict"])
        self.assertFalse(self.d["plays"][4]["strict"])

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
            self.assertEqual(sorted(plan["order"]), list(job.IDS))
            self.assertEqual(plan["choice"], plan["order"][0])
            c = plan["choices"][plan["choice"]]
            self.assertEqual(c["passed"][d["fault"]], play["strict"])
            self.assertEqual(c["scored"][d["fault"]], play["hit"])
            self.assertEqual(c["at"], play["steps"][1]["at"])
            actual = disturb(torch.tensor([c["action"]]), ratio, angle)
            torch.testing.assert_close(actual[0], torch.tensor(play["steps"][1]["action"]))


if __name__ == "__main__":
    unittest.main()
