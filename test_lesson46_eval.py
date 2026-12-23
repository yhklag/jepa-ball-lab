"""从保存的动作树复算逐组结果、单步消融和旧题错失。"""
import json
import unittest

import torch

from lesson46_eval import CAL, CHECK, N, OLD, REPORT, TEST, TRAIN, diagnosis, report, routes, summary


def tensors(group):
    return {k: torch.tensor(v) for k, v in group["audit"].items()}


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = json.loads(REPORT.read_text("utf8"))

    def test_seeds_and_legacy(self):
        splits = [TRAIN, CAL, TEST, CHECK, OLD]
        self.assertEqual(len(set().union(*splits)), sum(map(len, splits)))
        d = self.demo
        for split, stored in zip(splits, [d["trainSeeds"], d["calibrationSeeds"], d["seeds"],
                                          d["confirm"]["seeds"], d["oldSeeds"]], strict=True):
            self.assertEqual(list(split), stored)
        g = d["legacy"]
        old = g["rows"][0]
        self.assertEqual((old["same16"], old["available"], old["strictJoint"], old["missed"]),
                         (355, 239, 203, 36))
        data = tensors(g)
        self.assertEqual(diagnosis(summary(4, data), data)["rows"], g["rows"])
        previous = json.loads(REPORT.with_name("lesson45.json").read_text("utf8"))["stats"][4]["audit"]
        r = routes(data)[0]
        for key in ("kind", "hit", "strict", "available"):
            self.assertEqual(r[key].tolist(), [a[j] for a, j in zip(previous[key], previous["choice"][3], strict=True)])

    def test_rebuild_all_cells_and_ablations(self):
        for d in (self.demo, self.demo["confirm"]):
            parts = [tensors(g) for g in d["stats"]+[d["twin"]]]
            a, b = parts[4:]
            self.assertTrue(torch.equal(a["c0"], b["c0"]))
            self.assertTrue(torch.equal(a["same"], b["same"]))
            self.assertTrue(torch.equal(a["c1"][a["same"]], b["c1"][a["same"]]))
            for k in range(1, 3):
                self.assertTrue(torch.equal(a[f"c{k}"][..., 0], a[f"c{k}"][..., 1]))
            data = {key: torch.stack([part[key].unflatten(0, (-1, N)) for part in parts], 1).flatten(0, 2)
                    for key in parts[0]}
            data["located"] = torch.zeros_like(data["same"])
            data["located"][data["truth"] == 4] = a["located"]
            rebuilt = report(d["seeds"], data)
            for key in ("totals", "fixedFirst", "revert", "stats", "twin"):
                self.assertEqual(d[key], rebuilt[key], key)
            for r in d["stats"][4]["rows"][1:]:
                self.assertEqual(r["gainedStrict"], r["created"]+r["recovered"])
                self.assertEqual(r["strictJoint"], r["available"]-r["missed"])

    def test_default_replanned_score(self):
        for p in self.demo["plays"]:
            self.assertEqual((len(p["steps"]), len(p["path"])), (3, 80))
            for s, count in zip(p["steps"], (2, 3, 3), strict=True):
                self.assertEqual(len(s["routes"]), count)
                selected = s["routes"][s["choice"]]
                self.assertEqual(selected["path"], p["path"])
                self.assertEqual(selected["kind"], p["kind"])
                for r in s["routes"]:
                    self.assertAlmostEqual(r["actual"], .85*r["strict"]+.15*(r["hitAt"] > 0))
                other = [r["actual"] for j, r in enumerate(s["routes"]) if j != s["choice"]]
                self.assertAlmostEqual(s["credit"], selected["actual"]-sum(other)/len(other))


if __name__ == "__main__":
    unittest.main()
