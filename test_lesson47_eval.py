"""从公开逐局审计表重算六组结果、风险与旧题损失。"""
import json
import unittest

import torch

from lesson47 import REPORT
from lesson47_eval import CAL, CHECK, N, OLD, TEST, TRAIN, auc, diagnostic, legacy
from lesson47_report import summary
from lesson47_value import decide


def as_data(g):
    return {k: torch.tensor(v) for k, v in g["audit"].items()}


class TestLesson47(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads(REPORT.read_text("utf8"))

    def test_auc(self):
        self.assertEqual(auc(torch.tensor([.2, .4, .4, .5]), torch.tensor([0, 1, 0, 1]).bool()), .875)
        self.assertIsNone(auc(torch.zeros(3), torch.zeros(3).bool()))

    def test_old_and_splits(self):
        d = self.d
        splits = (TRAIN, CAL, OLD, TEST, CHECK)
        self.assertEqual(len(set().union(*splits)), sum(map(len, splits)))
        actual = (d["trainSeeds"], d["calibrationSeeds"], d["oldSeeds"], d["seeds"], d["confirm"]["seeds"])
        self.assertEqual(actual, tuple(list(k) for k in splits))
        self.assertEqual(d["fee"], d["calibration"]["fee"])
        # 旧题报告只保存停顿半边。按每个种子补一份占位，复核只读原停顿行。
        data = {k: v.unflatten(0, (-1, N)).repeat_interleave(2, 0).flatten(0, 1)
                for k, v in as_data(d["legacy"]).items()}
        self.assertEqual(legacy(data)["rows"], d["legacy"]["rows"])
        self.assertEqual(d["legacy"]["rows"][1]["lossAt"], [56, 6, 0])

    def test_replay_reviews_and_diagnostics(self):
        for batch in (self.d, self.d["confirm"]):
            groups = batch["stats"]+[batch["twin"]]
            parts = [as_data(g) for g in groups]
            for i, (g, data) in enumerate(zip(groups, parts, strict=True)):
                self.assertEqual(g["rows"], summary(i, data)["rows"])
                self.assertTrue(torch.equal(parts[0]["c0"], data["c0"]))
            same = parts[4]["same"]
            self.assertTrue(torch.equal(parts[4]["c1"][same], parts[5]["c1"][same]))
            data = {k: torch.stack([p[k].unflatten(0, (-1, N)) for p in parts], 1).flatten(0, 2)
                    for k in parts[0]}
            for i, record in enumerate(batch["risk"]):
                c = data[f"c{i}"]
                a, b = c[..., :2].unbind(-1)
                values = torch.zeros(*a.shape, 5, 3)
                values[a != b] = torch.tensor(record["predictions"])
                data[f"v{i}"] = values
                self.assertTrue(torch.equal(decide(i, a, b, values, self.d["fee"]), c))
                rebuilt = diagnostic(data, i, torch.tensor(record["baseRate"]))
                for key in ("n", "losses", "auc", "meanBrier", "baseBrier", "singleBrier"):
                    self.assertAlmostEqual(rebuilt[key], record[key])
                self.assertEqual(rebuilt["low"], record["low"])
                self.assertEqual(rebuilt["high"], record["high"])

    def test_scene(self):
        for i, play in enumerate(self.d["plays"]):
            self.assertEqual(len(play["path"]), 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            for step in play["steps"]:
                r = step["review"]
                self.assertEqual(len(r["values"]), 5)
                change = r["old"] != r["proposal"] and (i == 1 or (i > 1 and r["score"] > r["threshold"]))
                self.assertEqual(change, r["change"])
                self.assertEqual(step["choice"], r["proposal"] if change else r["old"])
                self.assertEqual(step["routes"][step["choice"]]["path"], play["path"])


if __name__ == "__main__":
    unittest.main()
