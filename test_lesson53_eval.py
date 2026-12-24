"""第53课。由逐局执行记录重建排名、校准、旧题损失与有解分母。"""
import json
import unittest

import torch

import lesson53 as lab
import lesson53_eval as job
from lesson50_world import disturb, disturbance
from server import control_fields


class Ranking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.d = json.loads(lab.REPORT.read_text("utf8"))
        cls.model = json.loads(lab.NETWORK.read_text("utf8"))

    def test_holdout(self):
        d = self.d
        groups = (d["trainSeeds"], d["calibrationSeeds"], d["oldSeeds"], d["seeds"],
                  d["confirm"]["seeds"], *[b["seeds"] for b in d["prior"]])
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        self.assertEqual(self.model["samples"], job.N*len(job.TRAIN))
        self.assertEqual(self.model["margin"], d["margin"])
        self.assertEqual(self.model["calibrationSeeds"], d["calibrationSeeds"])
        self.assertEqual(self.model["trainSeeds"], d["trainSeeds"])

    def test_original_and_limited(self):
        old = json.loads((lab.RUNS/"lesson45.json").read_text("utf8"))["stats"][4]["audit"]
        legacy = self.d["legacy"]["audit"]
        for key in ("strict", "kind", "hit"):
            self.assertEqual([s[0][0] for s in legacy[key]], [s[i] for s, i in zip(old[key], old["choice"][3])])
        previous = json.loads((lab.RUNS/"lesson52.json").read_text("utf8"))
        for data, check in zip([previous, previous["confirm"]], self.d["prior"], strict=True):
            actual = torch.tensor(data["limited"]["strict"])[:, [0, 7, 8, 9, 10, 11, 12]]
            order = torch.tensor(check["order"])
            self.assertEqual(check["rows"], [job.leaders(actual, o) for o in order.unbind(1)])
            g = data["stats"][4]
            total = torch.tensor(g["decisions"]["total"])[:, 1]
            keys = total[torch.tensor(g["audit"]["fault"]) == 1]
            self.assertTrue(torch.equal(order[:, 1], keys.argsort(dim=1, descending=True, stable=True)))

    def test_seven_commands(self):
        for batch in [self.d, self.d["confirm"]]:
            group = batch["stats"][4]
            d = {k: torch.tensor(v) for k, v in group["audit"].items()}
            self.assertEqual(job.summary(4, d)["rows"], group["rows"])
            self.assertEqual(d["fault"].bincount().tolist(), [0, 128, 128, 128])
            self.assertTrue((d["pool"][..., :2].norm(dim=-1) <= 1.40001).all())
            t = d["pool"][..., 2]
            self.assertTrue(((t >= 0) & (t <= 16) & (t == t.round())).all())
            self.assertTrue(torch.equal(d["order"], d["scores"].argsort(dim=2, descending=True, stable=True)))
            self.assertTrue(torch.equal(d["order"][:, :, 0], d["choice"]))
            self.assertFalse(d["choice"][:, 0].any())
            self.assertTrue(torch.equal(d["scores"][:, 5, 1:], d["scores"][:, 4, 1:]))
            torch.testing.assert_close(d["scores"][:, 5, 0], d["scores"][:, 4, 0]+batch.get("margin", self.d["margin"]))
            for key in ("strict", "hit"):
                all_results = d["all_"+key]
                picked = all_results.gather(2, d["choice"][:, None].expand(-1, 2, -1))
                self.assertTrue(torch.equal(picked, d[key]))
                zero = all_results[d["fault"] == 2, 1]
                self.assertTrue(torch.equal(zero, zero[:, :1].expand_as(zero)))
            for w in batch["stats"]+[batch["twin"]]:
                self.assertEqual(w["audit"]["fault"], group["audit"]["fault"])

    def test_rank_reversals(self):
        # 能分别完成任务不等于存在一条指令兼顾两种执行结果。
        for b, expected in zip((self.d, self.d["confirm"]), [(66, 41), (64, 35)], strict=True):
            a = b["stats"][4]["audit"]
            clean, limited = torch.tensor(a["all_strict"])[torch.tensor(a["fault"]) == 1].unbind(1)
            separately = (clean.any(1) & limited.any(1)).sum()
            jointly = (clean & limited).any(1).sum()
            self.assertEqual((int(separately), int(jointly)), expected)

    def test_calibration_and_matched(self):
        for batch in (self.d, self.d["confirm"]):
            d = {k: torch.tensor(v) for k, v in batch["stats"][4]["audit"].items()}
            self.assertEqual(job.calibration(d["raw"], d["all_strict"]), batch["calibration"]["before"])
            self.assertEqual(job.calibration(d["prob"], d["all_strict"]), batch["calibration"]["after"])
            for k, s in (("preview", d["scores"][:, 2]), ("simple", d["proxy"])):
                torch.testing.assert_close(s, d[k].mean(2)+.001*d["scores"][:, 1])

    def test_identical_observations_cannot_read_labels(self):
        n = len(self.model["mean"])
        features = torch.zeros(1, 7, n)
        frozen = torch.zeros(1, 7)
        one = lab.decide(self.model, features, frozen, frozen)
        two = lab.decide(self.model, features.clone(), frozen, frozen)
        self.assertTrue(torch.equal(one["order"], two["order"]))
        self.assertTrue(torch.equal(one["order"][0, 4], torch.arange(7)))
        self.assertFalse(one["order"][:, :, 0].any())

    @torch.no_grad()
    def test_same_observed_state_same_controller(self):
        # 让执行也从预演所见的第16帧状态出发，排除相机误差和假想挡板误差。
        env = lab.env
        models, controllers = lab.lab.interactive(), lab.frozen()
        op, wall = lab.lab.exam(1, 89, 4)
        opened = lab.lab.opening(op, wall)
        pos, vel, goal, _, _ = env.observed(opened)
        path = torch.cat([opened[8][0][:, 1:, :2], pos[:, None]], 1)
        same = (pos, vel, *opened[2:7], [path], *opened[8:])
        command = torch.tensor([[.7, -.23, 5.]])
        log = env.base.play(models, controllers, (pos, vel, goal), wall, same, command,
                            torch.ones(1), torch.zeros(1), None)
        prior = env.imagined(opened, torch.arange(1), wall, command,
                             torch.zeros(1, 16, dtype=torch.long), models, controllers, None)
        torch.testing.assert_close(prior["exact"], .85*(log["kind"] == 4)+.15*log["hit"])
        torch.testing.assert_close(prior["extra"][:, 0], log["reads"][-1]["prob"][:, 4])

    def test_demo(self):
        d = self.d
        _, ratio, angle = disturbance(1, d["seed"], d["fault"])
        ref = d["plays"][0]["plan"]["choices"]
        self.assertEqual(len(ref), 7)
        for p in d["plays"]:
            self.assertEqual(p["frames"], 80)
            self.assertEqual([r["decided"] for r in p["steps"]], [0, 16, 48])
            plan = p["plan"]
            choice = plan["order"][0]
            self.assertEqual(plan["choice"], choice)
            self.assertEqual(p["strict"], ref[choice]["strict"])
            self.assertEqual(p["hit"], ref[choice]["hit"])
            self.assertEqual(p["feedback"]["planned"], ref[choice]["action"])
            self.assertEqual(p["steps"][1]["at"], ref[choice]["at"])
            a = disturb(torch.tensor([p["feedback"]["planned"]]), ratio, angle)
            torch.testing.assert_close(a[0], torch.tensor(p["feedback"]["executed"]))
            for a, b in zip(ref, plan["choices"], strict=True):
                self.assertEqual({k: z for k, z in a.items() if k != "score"},
                                 {k: z for k, z in b.items() if k != "score"})
        args = {k: d[k] for k in ("seed", "goal", "world", "fault")}
        self.assertEqual(control_fields(list(args.items()), with_fault=True), args)
        with self.assertRaises(ValueError):
            control_fields(list(args.items())+[("truth", 4)], with_fault=True)


if __name__ == "__main__":
    unittest.main()
