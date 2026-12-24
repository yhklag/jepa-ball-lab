"""第52课。复核真实执行、反事实的可见信息、第80帧和保底计划。"""
from contextlib import closing
import json
import os
import unittest

import torch

import lesson52_eval as job
import lesson52_plan as plan
from lesson36_world import judge
from lesson40_world import exam, move
from lesson50_world import disturb, disturbance
from lesson51_plan import hypotheses
from server import control_fields


def audit(g):
    return {k: torch.tensor(v) for k, v in g["audit"].items()}


class Planning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.data = json.loads(job.REPORT.read_text("utf8"))

    def test_holdout_and_history(self):
        d = self.data
        sets = [d["oldSeeds"], d["trainSeeds"], d["calibrationSeeds"], d["seeds"], d["confirm"]["seeds"]]
        sets.extend(q["seeds"] for q in d["prior"])
        self.assertEqual(len(set().union(*sets)), sum(map(len, sets)))
        old = json.loads((job.RUNS/"lesson45.json").read_text("utf8"))["stats"][4]["audit"]
        for k in ("kind", "strict", "hit"):
            expected = torch.tensor(old[k])[torch.arange(384), torch.tensor(old["choice"][3])]
            self.assertTrue(torch.equal(audit(d["legacy"])[k][:, 0, 0], expected))
        self.assertEqual(d["legacy"]["rows"][0]["clean"]["strict"], 203)
        self.assertEqual(d["margin"], json.loads(job.NETWORK.read_text("utf8"))["margin"])

    def test_no_oracle_at_frame48(self):
        # 两个假想板对应的最佳动作相反。同一段可见历史下最多拿到一分。
        rewards = torch.eye(2)[None, None]
        tied = torch.tensor([[[[0, 16], [32, 48]]]])
        self.assertEqual(float(plan.feedback(rewards, tied)), 1.)
        split = tied+torch.tensor([0, 1])
        self.assertEqual(float(plan.feedback(rewards, split)), 2.)

    def test_rebuild_and_zero_impulse(self):
        for batch in (self.data, self.data["confirm"]):
            for g in [*batch["stats"], batch["twin"]]:
                d = audit(g)
                self.assertEqual(job.summary(g["world"], d)["rows"], g["rows"])
                self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
                self.assertEqual(g["audit"]["fault"], batch["twin"]["audit"]["fault"])
                for k in ("hit", "strict", "kind"):
                    null = d[k][d["fault"] == 2, 1]
                    self.assertTrue(torch.equal(null, null[:, :1].expand_as(null)))
                    target = torch.where(d["veto"], 0, 3)
                    self.assertTrue(torch.equal(d[k][torch.arange(g["n"]), :, target], d[k][:, :, 5]))

    def test_limited_replays_match_actual_execution(self):
        for batch in (self.data, self.data["confirm"]):
            d = audit(batch["stats"][4])
            mask = d["fault"] == 1
            for k in ("strict", "hit"):
                candidates = torch.tensor(batch["limited"][k])
                self.assertEqual(tuple(candidates.shape), (128, 13))
                for group in (0, 1, 2, 3, 5):
                    choice = d["choice"][mask, group]
                    j = torch.where(choice > 0, choice+6, choice) if group >= 3 else choice
                    self.assertTrue(torch.equal(d[k][mask, 1, group], candidates[torch.arange(128), j]))

    def test_rebuild_ranking_and_fallback(self):
        for batch in (self.data, self.data["confirm"]):
            g = batch["stats"][4]
            d = {k: torch.tensor(v) for k, v in g["decisions"].items()}
            pool, choices = d["pools"], audit(g)["choice"]
            self.assertTrue((pool[..., :2].norm(dim=-1) <= 1.40001).all())
            t = pool[..., 2]
            self.assertTrue(((t == t.round()) & (t >= 0) & (t <= 16)).all())
            self.assertTrue(torch.equal(d["short"][:, 0].argmax(1), choices[:, 1]))
            self.assertTrue(torch.equal(d["total"].argmax(-1), choices[:, 2:5]))
            goal = d["scores"] @ torch.tensor([.46, .35, .09, .10])
            torch.testing.assert_close(goal, d["total"])
            k = torch.arange(g["n"])
            net = choices[:, 3]
            gap = d["scores"][k, 1, net]-d["scores"][:, 1, 0]
            gain = d["total"][k, 1, net]-d["total"][:, 1, 0]
            keep = ((gain < self.data["margin"]) | (gap[:, 0] < 0) | (gap[:, 1] < 0) |
                    (gap[:, 3] < -.03))
            self.assertTrue(torch.equal(torch.where(keep, 0, net), choices[:, 5]))
            for v in (d["actions"][:, None], d["last"]):
                self.assertTrue(torch.equal(v[:, :, 5], v[k, :, torch.where(keep, 0, 3)]))

    def test_demo_and_api(self):
        d = self.data
        _, ratio, angle = disturbance(1, d["seed"], d["fault"])
        for p in d["plays"]:
            self.assertEqual([s["decided"] for s in p["steps"]], [0, 16, 48])
            self.assertEqual(len(p["path"]), 80)
            u = torch.tensor([p["feedback"]["planned"]])
            torch.testing.assert_close(disturb(u, ratio, angle)[0], torch.tensor(p["steps"][1]["action"]))
        self.assertEqual(d["plays"][1]["plan"]["choices"], d["plays"][2]["plan"]["choices"])
        self.assertEqual(d["plays"][3]["plan"]["choices"], d["plays"][5]["plan"]["choices"])
        self.assertFalse(d["plays"][0]["strict"])
        self.assertTrue(d["plays"][5]["strict"])
        values = {k: d[k] for k in ("seed", "world", "goal", "fault")}
        self.assertEqual(values, control_fields(list(values.items()), with_fault=True))
        with self.assertRaises(ValueError):
            control_fields(list(values.items())+[("truth", 4)], with_fault=True)

    def test_rollout_to_last_frame(self):
        (p, v, goal), w = exam(4, 5277, 4)
        packed = torch.cat([w, torch.zeros(4, 17)], 1)[:, None].expand(-1, 2, -1)
        a, t = plan.polar(p, 2, 16)
        out = plan.rollout(p, v, goal, packed, a, t, p.new_full((4, 2), 1e5), None)
        tail, at = plan.templates(p)
        first, speed, _ = move(p, v, w, 16, 32, a[:, 0], t[:, 0])
        for j in (0, 5, 17, 31):
            act = plan.limit((goal-first[:, -1])/6-speed) if not j else tail[:, j]
            end, _, _ = move(first[:, -1], speed, w, 48, 32, act, at[:, j].clamp_min(0))
            path = torch.cat([first, end], 1)
            minimum = (path-goal[:, None]).norm(dim=-1).unfold(1, 3, 1).amax(-1).amin(-1)
            torch.testing.assert_close(minimum, out[:, 0, j, 0, 0], atol=3e-5, rtol=0)
            self.assertTrue(torch.equal(judge(path, goal)[0], minimum <= 3))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "启用 AMD OpenCL 复核")
    def test_gpu_cpu_horizon(self):
        (p, v, goal), _ = exam(4, 5279, 4)
        packed = hypotheses(None, None, len(p), 7)
        a, t = plan.polar(p, 7, 16)
        args = p, v, goal, packed, a, t, p.new_full((4, 2), 1e5)
        with closing(job.GPU()) as gpu:
            torch.testing.assert_close(plan.rollout(*args, None), plan.rollout(*args, gpu),
                                       atol=4e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
