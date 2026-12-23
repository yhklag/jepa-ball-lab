"""第49课。只用保存的审计数据重算每一行，复核历史题与前瞻限制。"""
import json
import unittest

import torch

from lesson49_eval import (TRAIN, CAL, OLD, PRE1, PRE2, TEST, CHECK, REPORT, diagnostic,
                           fallback, scores, select, summary, load)
from lesson49_report import evaluate


def tensors(g):
    return {k: torch.tensor(v) for k, v in g["audit"].items()}


class FirstPlanAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads(REPORT.read_text("utf8"))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_frozen_and_held_out(self):
        d = self.d
        sets = [TRAIN, CAL, OLD, PRE1, PRE2, TEST, CHECK]
        self.assertEqual(len({seed for block in sets for seed in block}), sum(map(len, sets)))
        self.assertEqual([list(z) for z in sets], [d["trainSeeds"], d["calibrationSeeds"], d["oldSeeds"],
                                                   *d["priorSeeds"], d["seeds"], d["confirm"]["seeds"]])
        self.assertEqual(d["settings"], load()[1])
        self.assertIn(d["settings"], [r["settings"] for r in d["grid"]])
        self.assertEqual(d["legacy"]["rows"][1]["lostStrict"], 27)
        for g, n in zip(d["prior"], (23, 24)):
            self.assertEqual(g["rows"][1]["lossAt"][0], n)
            self.assertEqual(g["rows"][1]["lostStrict"], 24)
        for g in [d["legacy"], *d["prior"]]:
            self.assertEqual(g["rows"], summary(4, tensors(g))["rows"])

    def test_blind_decisions_and_report(self):
        d = self.d
        for batch in (d, d["confirm"]):
            info = scores(torch.tensor(batch["predictions"]), d["settings"])
            expected = select(info)
            groups = batch["stats"]+[batch["twin"]]
            pause = tensors(groups[4])
            self.assertEqual(diagnostic(pause, info), batch["confidence"])
            self.assertEqual(fallback(pause), batch["fallback"])
            self.assertEqual(batch["verification"]["mismatches"], 0)
            for w, g in enumerate(groups):
                data = tensors(g)
                self.assertEqual(summary(w, data)["rows"], g["rows"])
                self.assertTrue(torch.equal(data["c0"], pause["c0"]))
                self.assertTrue(torch.equal(data["c0"][:, 2:], expected))
                for k in ("c1", "c2"):
                    self.assertTrue((data[k][..., 1:] == data[k][..., 1:2]).all())
                results = evaluate(data)
                for r, row in zip(results, g["rows"], strict=True):
                    self.assertEqual(int(r["hit"].sum()), row["hits"])
                    self.assertLessEqual(row["strictJoint"], row["available"])
                    self.assertLessEqual(row["available"], row["firstAvailable"])
                    self.assertLessEqual(row["robust"], row["multiple"])
                    self.assertEqual(sum(row["lossAt"]), row["lostStrict"])
                    self.assertEqual(row["lostStrict"], g["rows"][1]["lostStrict"]-row["repaired"]+row["fresh"])
            self.assertTrue(torch.equal(pause["c1"][pause["same"]], tensors(groups[5])["c1"][pause["same"]]))
            for i, pair in enumerate(batch["cross"]):
                self.assertEqual(pair[i]["strict"], groups[4]["rows"][2+i]["strictJoint"])
                self.assertEqual(pair[i]["hits"], sum(g["rows"][2+i]["hits"] for g in groups))

    def test_interactive(self):
        d = self.d
        opening = d["opening"]
        self.assertEqual(opening["uncertain"], opening["gap"] <= opening["limit"])
        for i, play in enumerate(d["plays"]):
            self.assertEqual(len(play["path"]), 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            for step in play["steps"]:
                self.assertEqual(step["routes"][step["choice"]]["path"], play["path"])
            first = play["steps"][0]
            if i >= 4:
                key = ("value", "protected", "score")[i-4]
                self.assertEqual(first["choice"], int(first["routes"][1][key] > first["routes"][0][key]))
            for route in first["routes"]:
                self.assertLessEqual(route["robust"], route["viable"])
                self.assertLessEqual(route["viable"], 3)
                self.assertTrue(not route["strict"] or route["available"])


if __name__ == "__main__":
    unittest.main()
