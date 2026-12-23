"""用逐局记录重算学习策略、失败分解和第五个独立的风险头对照。"""
import json
import unittest

import torch

from lesson45_eval import CAL, CHECK, N, OLD, REPORT, TEST, TRAIN, load


class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPORT.read_text("utf8"))

    def test_frozen_splits(self):
        seeds = TRAIN+CAL+OLD+TEST+CHECK
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(self.data["seeds"], list(TEST))
        self.assertEqual(self.data["confirm"]["seeds"], list(CHECK))
        net = load()
        self.assertAlmostEqual(self.data["price"], float(net.price))
        self.assertAlmostEqual(self.data["margin"], float(net.margin))
        self.assertEqual(self.data["legacy"]["recovery"]["noOption"]["n"], 153)
        self.assertEqual(self.data["legacy"]["recovery"]["missed"]["n"], 22)

    def test_audit(self):
        for report in (self.data, self.data["confirm"]):
            groups = report["stats"]+[report["twin"]]
            self.assertEqual(len(groups), 6)
            for g in groups:
                n, a = g["n"], g["audit"]
                self.assertEqual(n, N*len(report["seeds"]))
                strict = torch.tensor(a["strict"])
                available = torch.tensor(a["count"]) > 0
                self.assertEqual(available.tolist(), a["available"])
                hit = torch.tensor(a["hit"])
                score = .85*strict+.15*hit
                regret = score.amax(1, keepdim=True)-score
                self.assertFalse((strict & ~available).any())
                self.assertTrue(torch.equal(regret, torch.tensor(a["regret"])))
                for r, c in zip(g["rows"]+[g["unweighted"]], a["choice"]+[a["ordinaryChoice"]], strict=True):
                    ix = torch.arange(n), torch.tensor(c)
                    self.assertEqual(r["hits"], int(hit[ix].sum()))
                    self.assertEqual(r["strictJoint"], int(strict[ix].sum()))
                    self.assertEqual(r["missed"], int((available[ix] & ~strict[ix]).sum()))
                    self.assertEqual(r["severe"], int((regret[ix] >= .70).sum()))
            pause = groups[4]
            for key, row_key in (("n", "n"), ("strict", "strictJoint"), ("available", "available")):
                count = sum(v[key] for v in pause["recovery"].values())
                self.assertEqual(count, pause["n"] if key == "n" else pause["rows"][-1][row_key])
