"""第48课。复查新题、原题、逐分支选择与可点击的实录。"""
import json
import unittest

import torch

from lesson48_eval import CAL, CHECK, OLD, PRE1, PRE2, REPORT, TEST, TRAIN, summary, switches
from lesson48_value import load


def tensors(group):
    return {k: torch.tensor(z) for k, z in group["audit"].items()}


class PlanReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(REPORT.read_text("utf8"))

    def test_split_and_replay(self):
        d = self.report
        sets = [TRAIN, CAL, OLD, PRE1, PRE2, TEST, CHECK]
        self.assertEqual(len({seed for seeds in sets for seed in seeds}), sum(map(len, sets)))
        self.assertEqual([list(z) for z in sets], [d["trainSeeds"], d["calibrationSeeds"], d["oldSeeds"],
                                                   *d["priorSeeds"], d["seeds"], d["confirm"]["seeds"]])
        self.assertEqual(d["settings"], load()[1])
        self.assertIn(d["settings"], [row["settings"] for row in d["grid"]])
        self.assertEqual(d["legacy"]["rows"][2]["lostStrict"], 21)
        for metric in ("broken", "rescued"):
            self.assertEqual([g["rows"][2][metric] for g in d["prior"]], [6, 4])

    def test_route_audit(self):
        d = self.report
        groups = [d["legacy"], *d["prior"]]
        for batch in (d, d["confirm"]):
            scenes = batch["stats"]+[batch["twin"]]
            groups.extend(scenes)
            self.assertTrue(all(g["audit"]["c0"] == scenes[0]["audit"]["c0"] for g in scenes))
            pause, twin = map(tensors, scenes[4:])
            same = pause["same"]
            self.assertTrue(torch.equal(pause["c1"][same], twin["c1"][same]))
        for g in groups:
            x = tensors(g)
            self.assertEqual(g["rows"], switches(summary(g["world"], x), x)["rows"])
            lock = g["rows"][3]
            for row in g["rows"]:
                self.assertEqual(sum(row["lossAt"]), row["lostStrict"])
                self.assertEqual(row["strictJoint"]-lock["strictJoint"],
                                 row["gainedVsLock"]-row["lostVsLock"])
            self.assertEqual([lock["broken"], lock["rescued"], *lock["switches"]], [0]*4)
            self.assertTrue((x["c0"][:, 2:] == x["c0"][:, 2:3]).all())
            for i in range(3):
                c, source = x[f"c{i}"], x[f"source{i}"]
                self.assertTrue(torch.equal(c[..., :2].gather(-1, source), c))

    def test_interactive_decisions(self):
        for i, play in enumerate(self.report["plays"]):
            self.assertEqual(len(play["path"]), 80)
            self.assertEqual([s["decided"] for s in play["steps"]], [0, 16, 48])
            before = play["steps"][0]["plan"]["initial"]
            for step in play["steps"]:
                p = step["plan"]
                self.assertEqual(before, p["before"])
                self.assertEqual(step["choice"], p["proposal"] if p["after"] else p["old"])
                self.assertEqual(step["routes"][step["choice"]]["path"], play["path"])
                if step["decided"] and i >= 4:
                    ok = i != 6 or p["evidence"] >= self.report["settings"]["evidence"]
                    self.assertEqual(p["switched"], ok and p["old"] != p["proposal"]
                                     and p["score"] > p["threshold"])
                before = p["after"]
        self.assertEqual([p["hitAt"] for p in self.report["plays"][:3]], [41, 41, 0])
        self.assertEqual(self.report["plays"][-1]["hitAt"], 41)


if __name__ == "__main__":
    unittest.main()
