"""第三十六课。检查两种目标输入、辅助损失隔离、逐帧实录和训练后的盲测。"""
import json
import os
import unittest

import torch

from lesson4 import frozen_encoder
from lesson20_train import precise_gpu
import lesson36 as lab
import lesson36_train as job
from lesson36_world import INTERVAL, LIMIT, TURNS, judge, scene
from model import DIM
from physics import render


class VisualGoalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.weights = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)

    def test_inputs_and_gradients(self):
        # 同一组权重，绝对目标给零与相对目标给当前帧，送入动作头的目标项都应为零。
        net = lab.Controller(False)
        past = torch.randn(5, 4, DIM)
        h = net.observe(past)
        now = past[:, -1]
        a = net.act(h, now, torch.zeros_like(now))
        net.relative = True
        torch.testing.assert_close(a, net.act(h, now, now))
        net.future(h, torch.ones(5, 2)).square().mean().backward()
        self.assertGreater(net.state[0].weight.grad.abs().sum(), 0)
        self.assertIsNone(net.actor[0].weight.grad)
        for group in self.weights:
            # 同种子不开预测的两组，预测头均未学到信号。执行端不能调用此头。
            self.assertTrue(torch.equal(group[0]["readout.weight"], group[2]["readout.weight"]))
            self.assertFalse(torch.equal(group[1]["readout.weight"], group[0]["readout.weight"]))

    def test_blind_scene_and_target_pair(self):
        x, v, g = scene(256, 91, 0)
        for world in (2, 3):
            for a, b in zip((x, v, g), scene(256, 91, world)):
                self.assertTrue(torch.equal(a, b))
        edge = scene(256, 91, 1)[2]
        self.assertTrue(((edge < 7) | (edge > 25)).any(-1).all())
        encoder, team = lab.interactive()
        x, v, right = scene(32, 9, 5)
        left = right.clone()
        left[:, 0] = 32-right[:, 0]
        images = render(lab.history(x, v))
        for model in team:
            l = lab.decide(encoder, model, images, render(left))
            r = lab.decide(encoder, model, images, render(right))
            self.assertTrue(((l[:, 0] < 0) & (r[:, 0] > 0)).all())

    def test_replay_and_limits(self):
        for world in range(6):
            goal = [24, 9] if world != 4 else [6, 16]
            result = lab.run_experiment(7, world, goal)
            now, target, change = torch.tensor(result["features"])
            torch.testing.assert_close(change, target-now)
            if world == 0:
                for k, v in result.items():
                    self.assertEqual(v, self.report[k])
            for play in result["plays"]:
                t = play["frames"]
                self.assertEqual(len(play["path"]), t)
                self.assertEqual(len(play["actions"]), (t-1)//INTERVAL+1)
                self.assertLessEqual(t, INTERVAL*TURNS)
                self.assertTrue((torch.tensor(play["actions"]).norm(dim=1) <= LIMIT+1e-5).all())
                hit, frames = judge(torch.tensor([play["path"]]), torch.tensor([goal]))
                self.assertEqual((bool(hit[0]), int(frames[0])), (play["hit"], t))

    def test_report_counts(self):
        r = self.report
        stats = job.summarize(r["runs"], r["stats"]["device"])
        self.assertEqual(json.loads(json.dumps(stats)), r["stats"])
        for run in r["runs"]:
            for w, pairs in enumerate(run["paired"]):
                for row, counter in zip(run["rows"], pairs):
                    self.assertEqual(counter["saved"]-counter["lost"],
                                     run["rows"][3]["hits"][w]-row["hits"][w])
                    self.assertLessEqual(row["first"][w], row["hits"][w])
                    self.assertTrue(job.N <= row["pushes"][w] <= 3*job.N)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            enc = frozen_encoder()[0].to("cuda")
            # 从零重训互动页的主模型，再用所有十二份权重复核全量考题。
            trained, _ = job.train(3, job.SEEDS[0], job.dataset(enc, "cuda"), "cuda")
            for k, v in trained.items():
                torch.testing.assert_close(v, self.weights[0][3][k])
            for weights, run in zip(self.weights, self.report["runs"], strict=True):
                actual = job.examine(enc, weights, run["seed"], "cuda")
                self.assertEqual(actual, run)


if __name__ == "__main__":
    unittest.main()
