"""第75课。从逐局实录独立重算探索代价、严格胜局、三关修复和每秒收益。"""
import json
from pathlib import Path
from statistics import median
import unittest


RUNS = Path(__file__).resolve().parent/"runs"


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = RUNS/"lesson75.json"
        if not path.is_file():
            raise unittest.SkipTest("尚无第75课实测报告")
        cls.data = json.loads(path.read_text("utf8"))
        cls.batches = (cls.data, cls.data["confirm"])

    def test_previous_and_legacy(self):
        last = json.loads((RUNS/"lesson74.json").read_text("utf8"))
        won = missed = 0
        for batch in (last, last["confirm"]):
            a = batch["stats"][4]["audit"]
            for i, fault in enumerate(a["fault"]):
                if fault == 1:
                    cap = a["outcomes"][i][1][1]
                    ok = cap[a["choice"][i][9]]
                    won += ok
                    missed += any(cap) and not ok
        history = self.data["history"]
        self.assertEqual((won, missed), (59, 77))
        self.assertEqual((history["old"], history["missed"]), (won, missed))
        self.assertEqual(history["won"], won+history["recovered"]-history["spoiled"])

        legacy = self.data["legacy"]
        clean = [s[0] for s in legacy["audit"]["strict"]]
        self.assertEqual(sum(y[0] for y in clean), 203)
        for g, row in enumerate(legacy["rows"]):
            self.assertEqual(row["loss45"], sum(y[0] and not y[g] for y in clean))
            self.assertEqual(row["gain45"], sum(not y[0] and y[g] for y in clean))

    def test_decisions_and_repairs(self):
        for b in self.batches:
            pause, twin = b["stats"][4], b["twin"]["audit"]
            a = pause["audit"]
            self.assertEqual(len(a["arm"]), 384)
            self.assertEqual(a["fault"].count(1), 128)
            for world in (*b["stats"], b["twin"]):
                self.assertEqual(world["audit"]["arm"], a["arm"])
                self.assertEqual(world["audit"]["fault"], a["fault"])
            for g in range(11):
                active = located = split = picked = coverage = refuted = reliable = possible = 0
                for i, arms in enumerate(a["arm"]):
                    arm = arms[g]
                    self.assertIn(arm, (0, 1))
                    active += arm
                    located += a["location"][i][arm]
                    p, q = a["horizontal"][i][arm], twin["horizontal"][i][arm]
                    split += any(abs(x-y) > .001 for x, y in zip(p, q, strict=True))
                    normal, cap = a["outcomes"][i][arm]
                    ids = a["order"][i][g]
                    self.assertEqual(sorted(ids), list(range(9)))
                    j = a["choice"][i][g]
                    self.assertEqual(j, ids[0])
                    allowed = ids[:1] if g < 2 else ids
                    self.assertEqual(a["strict"][i][0][g], normal[j])
                    if a["fault"][i] == 1:
                        self.assertEqual(a["strict"][i][1][g], cap[j])
                        picked += cap[j]
                        coverage += any(cap[k] for k in allowed)
                    # 分母始终追踪固定首推的旧提议，分子取本组实际选择的首推。
                    anchor = a["anchor"][i]
                    if a["outcomes"][i][0][0][anchor] and not a["proof"][i][0][anchor]:
                        refuted += 1
                        wins = [normal[k] and cap[k] and a["proof"][i][arm][k] for k in allowed]
                        reliable += wins[0]
                        possible += any(wins)
                diag, repair = b["diagnosis"]["routes"][g], b["repair"][g]
                self.assertEqual((diag["active"], diag["located"], diag["split"]), (active, located, split))
                self.assertEqual((diag["picked"], diag["coverage"]), (picked, coverage))
                if g in (2, 9, 10):
                    prior = a["previousTop"] if g == 2 else [c[8] for c in a["choice"]]
                    swaps = sum(j != c[g] and f == 1 for j, c, f in zip(prior, a["choice"], a["fault"]))
                    self.assertEqual(diag["swaps"], swaps)
                self.assertEqual(pause["rows"][g]["byFault"][0]["strict"], picked)
                self.assertEqual((repair["refuted"], repair["reliable"], repair["possible"]),
                                 (refuted, reliable, possible))

    def test_incremental_time(self):
        timing = self.data["timing"]
        clocks = timing["batches"]
        self.assertEqual([c["seed"] for c in clocks], self.data["seeds"]+self.data["confirm"]["seeds"])
        for c in clocks:
            self.assertEqual(len(c["repeats"]), 3)
            for g in range(3, 11):
                t = median(r[g] for r in c["repeats"])
                self.assertGreater(t, 0)
                self.assertAlmostEqual(c["seconds"][g], t)
        for rate, indices in zip(timing["rates"], ((0,), (1,), (0, 1)), strict=True):
            seconds = net = 0
            for i in indices:
                wins = self.batches[i]["diagnosis"]["routes"]
                net += wins[10]["picked"]-wins[3]["picked"]
                for c in clocks[3*i:3*i+3]:
                    seconds += c["seconds"][10]-c["seconds"][3]
            self.assertAlmostEqual(rate["seconds"], seconds)
            self.assertEqual(rate["net"], net)
            if seconds > 0:
                self.assertAlmostEqual(rate["perSecond"], net/seconds, places=5)
            else:
                self.assertIsNone(rate["perSecond"])


if __name__ == "__main__":
    unittest.main()
