"""从逐局记录重算分母，防止把配对题或未选路线计进成绩。"""
import json
import unittest

import torch

from lesson44_eval import CAL, CHECK, N, OLD, REPORT, TEST, TRAIN, load


class ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPORT.read_text("utf8"))

    def test_splits_and_calibration(self):
        batches = TRAIN+CAL+TEST+CHECK+OLD
        self.assertEqual(len(batches), len(set(batches)))
        d = self.data
        self.assertEqual(d["price"], float(load().price))
        self.assertEqual(d["legacy"]["rows"][0]["hits"], 155)
        self.assertEqual(d["seeds"], d["coarse"]["seeds"])
        self.assertEqual(d["seeds"], list(TEST))
        self.assertEqual(d["confirm"]["seeds"], list(CHECK))

    def test_paired_audit(self):
        for data in (self.data, self.data["confirm"], self.data["coarse"]):
            n = len(data["seeds"])*N
            groups = data["stats"]+[data["twin"]]
            for g in groups:
                self.assertEqual(g["n"], n)
                a = g["audit"]
                hit, strict = torch.tensor(a["hit"]), torch.tensor(a["strict"])
                reward = .85*strict+.15*hit
                loss = reward.amax(1, keepdim=True)-reward
                for row, policy in zip(g["rows"], a["decisions"], strict=True):
                    ix = torch.arange(n), torch.tensor(policy["choice"])
                    self.assertEqual(row["hits"], int(hit[ix].sum()))
                    self.assertEqual(row["strictJoint"], int(strict[ix].sum()))
                    self.assertAlmostEqual(row["meanRegret"], float(loss[ix].double().mean()))
                    self.assertAlmostEqual(row["regretMAE"], float((torch.tensor(policy["regret"])-loss).abs().double().mean()))
            possible = sum(map(any, groups[4]["audit"]["strict"]))
            self.assertEqual(data["oracleStrict"], possible)
            self.assertEqual(data["missed"], possible-data["totals"][-1]["strictJoint"])
            self.assertGreaterEqual(data["sameChoice"], data["sameInputs"])
