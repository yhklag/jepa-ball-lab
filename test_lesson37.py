"""第三十七课。检查先交卷再观察、隐藏环境不泄漏、修正器与真实 GPU 复现。"""
import json
import os
import unittest

import torch

from lesson20_train import precise_gpu
import lesson37 as lab
from lesson37_correct import inspect
import lesson37_eval as job
import lesson37_model as m
from lesson36_world import LIMIT, scene
from physics import render


class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.models = lab.interactive()
        cls.report = json.loads(lab.REPORT.read_text("utf8"))

    def test_segments_and_supervision(self):
        past = torch.randn(4, 4, 8)
        action = torch.randn(4, 2)
        params = set()
        for i, net in enumerate(self.models[-1]):
            params.add(sum(p.numel() for p in net.parameters()))
            out = net(past, action)
            self.assertEqual(out.shape, (4, 1 if i < 4 else 48, 8))
            if i > 4:
                torch.testing.assert_close(out[:, :16], net(past, action, 16))
            with self.assertRaises(ValueError):
                net(past, action, 15)
        self.assertEqual(len(params), 1)

    def test_blind_forecast_and_feedback(self):
        opening = scene(16, 313, 0)
        free = lab.flight(self.models, opening, 0)
        for world in (2, 3, 4):
            r = lab.flight(self.models, opening, world)
            self.assertTrue(torch.equal(r["action"], free["action"]))
            for x, y in zip(r["forecasts"], free["forecasts"]):
                self.assertTrue(torch.equal(x, y))
            for name in ("reset", "corrected"):
                self.assertTrue(torch.equal(r[name][:, :16], free["forecasts"][m.MAIN][:, :16]))
            if world != 4:
                self.assertFalse(torch.equal(r["corrected"][:, 16:], r["reset"][:, 16:]))
        # 只看同一段真实前缀时，误差判断应与现场一致。
        p, _, _ = opening
        prefix = torch.cat([p[:, None], r["path"][:, :16]], 1)
        check = inspect(render(prefix), r["forecasts"][m.MAIN][:, :16])
        for k in check:
            torch.testing.assert_close(check[k], r["feedback"][0][k])

    def test_estimates_not_fixed_to_exam(self):
        t = torch.arange(17, dtype=torch.float32)[:, None]
        p = torch.tensor([11., 15.])
        v = torch.tensor([.70, .15])
        nominal = (p+t*v)[None, 1:]
        acceleration = torch.tensor([-.031, .024])
        curve = p+t*v+t*(t+1)*acceleration/2
        a = inspect(render(curve[None]), nominal)
        self.assertEqual(int(a["kind"]), 1)
        torch.testing.assert_close(a["params"][0], acceleration, atol=.004, rtol=0)
        fade = p+v*.87*(1-.87**t)/.13
        r = inspect(render(fade[None]), nominal)
        self.assertEqual(int(r["kind"]), 2)
        self.assertAlmostEqual(float(r["params"][0, 0]), .87, delta=.012)
        # 即使观测到加速度，预测完全正确时也不应报告异常。
        self.assertFalse(bool(inspect(render(curve[None]), curve[None, 1:])["alarm"]))

    def test_reflection_and_boundary(self):
        t = torch.arange(17, dtype=torch.float32)
        x = 10+t
        xy = torch.stack([x, t*0+14], -1)
        reflected = xy.clone()
        reflected[:, 0] = 19.4-(x-19.4).abs()
        belief = inspect(render(reflected[None]), xy[None, 1:])
        self.assertEqual(int(belief["kind"]), 3)
        self.assertAlmostEqual(float(belief["params"][0, 0]), 19.4, delta=.1)
        # 反射点移到球场右边界，不能把正常碰边推断成隐藏板。
        reflected[:, 0] += 11
        self.assertEqual(int(inspect(render(reflected[None]), xy[None, 1:])["kind"]), 0)

    def test_seed_replay(self):
        actual = lab.run_experiment(7, 3, [24, 9])
        for k, value in actual.items():
            self.assertEqual(value, self.report[k])
        for w in range(6):
            d = lab.run_experiment(7, w, [24, 9])
            for play in d["plays"]:
                self.assertEqual(play["actions"][0], d["flight"]["action"])
                self.assertEqual(play["frames"], len(play["path"]))
                self.assertEqual(len(play["actions"]), (play["frames"]-1)//16+1)
                self.assertEqual(len(play["feedback"]), len(play["actions"])-1)
                for plan in play["plans"]:
                    self.assertEqual(len(plan), 16)
                self.assertLessEqual(float(torch.tensor(play["actions"]).norm(dim=-1).max()), LIMIT+1e-5)

    def test_report_accounting(self):
        for raw, key in (("runs", "stats"), ("freshRuns", "fresh")):
            data = self.report[key]
            self.assertEqual(json.loads(json.dumps(job.summarize(self.report[raw], data["device"]))), data)
            for r in data["control"]:
                self.assertEqual(r["hits"][2]-r["hits"][1], r["saved"]-r["lost"])
                self.assertEqual(r["hits"][2]-r["hits"][0], r["vs36Saved"]-r["vs36Lost"])
            for r in data["open"]:
                self.assertEqual(sum(r["modes"]), data["n"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            weights = torch.load(m.WEIGHTS, weights_only=True, map_location="cpu")["weights"]
            actors = torch.load(lab.ACTORS, weights_only=True, map_location="cpu")
            for i, states in enumerate(weights):
                models = lab.load_models(states, actors[i], "cuda")
                if i == 0:
                    data = m.dataset(models[0], "cuda")
                    trained, _ = m.train(m.MAIN, m.SEEDS[0], data, "cuda")
                    for k, v in trained.items():
                        torch.testing.assert_close(v, states[m.MAIN][k])
                for group in ("runs", "freshRuns"):
                    expected = self.report[group][i]
                    self.assertEqual(job.exam(models, expected["seed"]), expected)


if __name__ == "__main__":
    unittest.main()
