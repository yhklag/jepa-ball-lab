"""第50课。按存档复算全部成绩，确认干扰前盲选、预算、末推与接手者一致。"""
import json
import unittest

import torch

from lesson50_eval import CAL, CHECK, N, OLD, PRE1, PRE2, REPORT, TEST, TRAIN, diagnose, load, summary
from lesson50_value import value
from server import control_fields


def tensors(group):
    return {k: torch.tensor(v) for k, v in group["audit"].items()}


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(REPORT.read_text("utf8"))

    def test_samples_and_history(self):
        d = self.data
        seeds = (TRAIN, CAL, OLD, PRE1, PRE2, TEST, CHECK)
        self.assertEqual(len(set().union(*seeds)), sum(map(len, seeds)))
        self.assertEqual(list(map(list, seeds)), [d["trainSeeds"], d["calibrationSeeds"], d["oldSeeds"],
                                                   *d["priorSeeds"], d["seeds"], d["confirm"]["seeds"]])
        self.assertEqual(d["settings"], load()[1])
        for group, cfg in enumerate(d["settings"], 3):
            self.assertIn(cfg, [r["config"] for r in d["grid"] if r["group"] == group])
        self.assertEqual([(r["changed"], r["won"], r["lost"]) for r in d["prior"]], [(19, 3, 4), (26, 1, 7)])
        self.assertEqual(d["legacy"]["rows"][0]["loss45"], 31)
        self.assertEqual(summary(4, tensors(d["legacy"]))["rows"], d["legacy"]["rows"])

    def test_two_controllers_and_full_tree_bounds(self):
        from lesson50_report import evaluate
        d = tensors(self.data["legacy"])
        _, a, b, *_ = evaluate(d)
        possible = a["strict"][:, 0] | b["strict"][:, 0]
        self.assertEqual(int((d["old"] & ~possible).sum()), 26)
        self.assertEqual(int((d["old"] & ~d["strict"][:, 0].any((-1, -2))).sum()), 12)
        self.assertEqual([sum(r[k] for r in self.data["prior"]) for k in ("possible", "either", "afterMid")],
                         [5, 3, 0])

    def test_rebuild_all_metrics(self):
        d = self.data
        for batch in (d, d["confirm"]):
            self.assertEqual(batch["verification"]["mismatches"], 0)
            self.assertLess(batch["verification"]["maxError"], .0001)
            pause = tensors(batch["stats"][4])
            delta = torch.tensor(batch["predictions"]["delta"])
            cfg = d["settings"][1]
            base = pause["owner"][:, 0]
            swap = value(delta, cfg["goal"]) > cfg["threshold"]
            self.assertTrue(torch.equal(torch.where(swap, 1-base, base), pause["owner"][:, 4]))
            self.assertEqual(diagnose(pause, dict(delta=delta, base=base)), batch["diagnostics"])
            for i, group in enumerate(batch["stats"]+[batch["twin"]]):
                r = tensors(group)
                self.assertEqual(summary(i, r)["rows"], group["rows"])
                self.assertTrue(torch.equal(r["first"], pause["first"]))
                self.assertTrue(torch.equal(r["fault"], pause["fault"]))
                self.assertEqual(r["fault"].bincount().tolist(), [0, N, N, N])
                for j in (5, 6):
                    self.assertTrue(torch.equal(r["mid"][:, j], r["mid"][:, 4]))
                    self.assertTrue(torch.equal(r["tail"][:, 0, :, j], r["tail"][:, 0, :, 4]))

    def test_replay_budget_and_consistency(self):
        d = self.data
        for play in d["plays"]:
            self.assertEqual(play["frames"], 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            self.assertEqual(len(play["steps"][0]["routes"]), 1)
            mid = play["steps"][1]
            review = play["review"]
            key = "keep" if review["owner"] == review["base"] else "change"
            self.assertEqual(mid["choice"], review[key])
            self.assertEqual(mid["action"], play["feedback"]["executed"])
            for step in play["steps"]:
                route = step["routes"][step["choice"]]
                self.assertEqual(route["path"], play["path"])
                for r in step["routes"]:
                    self.assertEqual(r["path"][:step["decided"]], play["path"][:step["decided"]])
                    self.assertAlmostEqual(r["actual"], .85*r["strict"]+.15*(r["hitAt"] > 0))

    def test_fault_required_only_for_this_lesson(self):
        common = [("seed", 10), ("goal", [10, 10]), ("world", 4)]
        self.assertEqual(control_fields(common), dict(common))
        for f in range(4):
            self.assertEqual(control_fields(common+[("fault", f)], with_fault=True)["fault"], f)
        for extra in ([], [("fault", False)], [("fault", 4)], [("fault", 2), ("fault", 1)]):
            with self.assertRaises(ValueError):
                control_fields(common+extra, with_fault=True)


if __name__ == "__main__":
    unittest.main()
