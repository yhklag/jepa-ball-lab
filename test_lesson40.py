"""第四十课。时间规律、可见证据、动静判断、三推预算与 AMD 推演。"""
from contextlib import closing
import os
import unittest

import torch

from lesson36_world import LIMIT
from lesson37 import interactive
from lesson40 import describe, play
from lesson40_eval import score, summarize
from lesson40_filter import assess, bank, observe
from lesson40_plan import GPU, POLICIES, forecast, information
from lesson40_world import WORLDS, curves, exam, move
from physics import render


class Lesson40(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = interactive()

    def test_matched_openings_and_motion(self):
        opening, fixed = exam(16, 40101, 0)
        for world in range(len(WORLDS)):
            op, wall = exam(16, 40101, world)
            torch.testing.assert_close(op, opening)
            torch.testing.assert_close(wall[:, :3], fixed[:, :3])
            path = curves(wall)
            self.assertEqual(path.shape, (16, 81, 3))
            torch.testing.assert_close(path[:, 0], fixed[:, :3])
            torch.testing.assert_close(path[:, :, 0], fixed[:, :1].expand(-1, 81))
            length = fixed[:, 2:3]-fixed[:, 1:2]
            torch.testing.assert_close(path[:, :, 2]-path[:, :, 1], length.expand(-1, 81))
            # 三个窗口都避开转折帧，分别检验开始、中段与结束时的速度。
            speed = wall[:, 3]
            if world in (1, 2):
                self.assertTrue(((2*world-3)*speed > 0).all())
            if world:
                self.assertGreater(speed.abs().std(), 0)
            else:
                self.assertFalse(speed.any())
            for t, ratio in ((0, 1), (32, (1, 1, 1, -1, 0)[world]), (72, 1)):
                torch.testing.assert_close(path[:, t+1, 1]-path[:, t, 1], ratio*speed)

    def test_subframe_collision_and_delayed_push(self):
        # 在半帧穿过 x=16，板底恰为 18.5。整帧起点或终点判碰都会错一球。
        p = torch.tensor([[15., 18.3], [15., 18.7]])
        v = torch.tensor([[2., 0.]]).expand_as(p)
        wall = torch.tensor([[16., 10., 18., 1., 81., 81., 0.]])
        action = torch.zeros_like(p)
        delay = torch.zeros(2, dtype=torch.long)
        path, vel, hit = move(p, v, wall, 0, 1, action, delay)
        self.assertEqual(hit[:, 0].tolist(), [True, False])
        self.assertEqual(path[:, 0, 0].tolist(), [15., 17.])
        self.assertEqual(vel[:, 0].tolist(), [-2., 2.])
        self.assertTrue(move(p, v, wall, 1, 1, action, delay)[2].all())
        path, _, _ = move(p, action, wall, 16, 4, -v, delay+2)
        self.assertEqual(path[0, :, 0].tolist(), [15., 15., 13., 11.])

    def test_hidden_tail_cannot_change_belief(self):
        p = torch.tensor([[10., 16.]]).repeat(2, 1)
        v = torch.tensor([[1., 0.]]).repeat(2, 1)
        walls = torch.tensor([[13., 8., 24., 0., 81., 81., 0.], [24., 8., 24., 0., 81., 81., 0.]])
        action, delay = torch.zeros_like(p), torch.zeros(2, dtype=torch.long)
        path = move(p, v, walls, 0, 8, action, delay)[0]
        images = render(path)
        torch.testing.assert_close(images[0, :3], images[1, :3])
        prior = torch.tensor([[.4, .6]]).repeat(2, 1).log()
        for frames in (0, 3, 8):
            logw = observe(prior, walls, p, v, action, delay, 0, images, delay+frames)
            if frames < 8:
                torch.testing.assert_close(logw, prior)
            else:
                self.assertEqual(logw.argmax(1).tolist(), [0, 1])

    def test_forecast_stops_evidence_on_goal(self):
        # 两球均于第 11 帧碰板，第一球第 3 帧已达标，第二球保留第二个八帧窗。
        p = torch.tensor([[5., 16.]]).repeat(2, 1)
        v = torch.tensor([[1., 0.]]).repeat(2, 1)
        goal = torch.tensor([[7., 16.], [26., 16.]])
        walls = torch.tensor([[[16., 5., 25., 0., 81., 81., 0.]]]).repeat(2, 1, 1)
        _, pattern, _ = forecast(p, v, goal, walls, torch.zeros(2, 1, 2), 1, 16, None)
        self.assertEqual(pattern.flatten().tolist(), [0., 2.])

    def test_information_about_motion_only(self):
        pattern = torch.tensor([[[0., 0., 15., 15.], [0., 1., 0., 1.], [2., 2., 2., 2.]]]).repeat(2, 1, 1)
        dynamic = torch.tensor([[False, False, True, True], [False]*4])
        torch.testing.assert_close(information(pattern, dynamic), torch.tensor([[1., 0., 0.], [0., 0., 0.]]))

    def test_balanced_prior_and_defer(self):
        for expanded in (False, True):
            for legacy in (False, True):
                _, kinds, prior = bank(expanded, legacy)
                mass, decision = assess(prior[None].softmax(1), kinds, True)
                self.assertAlmostEqual(float(mass[0, 0]), .5, places=5)
                self.assertEqual(int(decision), -1)
        post = torch.tensor([[.5, .2, .3], [.71, .12, .17], [.2, .45, .35], [.31, .4, .29]])
        self.assertEqual(assess(post, torch.arange(3), True)[1].tolist(), [-1, 0, 1, -1])
        self.assertEqual(assess(post, torch.arange(3), False)[1].tolist(), [0, 0, 1, 1])

    def test_same_past_same_timing(self):
        opening, walls = exam(1, 40104, 4)
        op = tuple(t.repeat(2, 1) for t in opening)
        walls = walls.repeat(2, 1)
        walls[1, 4:] = torch.tensor([81., 81., 0.])
        r = play(self.models, op, walls, 4)
        torch.testing.assert_close(r["path"][0, :16], r["path"][1, :16])
        for key in ("action", "at", "gain"):
            value = r["steps"][1][key]
            torch.testing.assert_close(value[0], value[1])

    def test_scoring_cutoff_and_deferred_denominator(self):
        # 第 20 帧后才施力，第 31 帧恰在板上，第 32 帧才能看出与静板的区别。
        p = torch.tensor([[5., 19.]]).repeat(3, 1)
        v = torch.zeros_like(p)
        wall = torch.tensor([[16., 10., 18., .1, 81., 81., 0.]]).repeat(3, 1)
        push = torch.tensor([[1., 0.]]).repeat(3, 1)
        steps = [dict(decided=t, at=torch.full((3,), at), action=a)
                 for t, at, a in ((0, 0, v), (16, 20, push), (48, 48, push))]
        path = move(p, v, wall, 0, 80, push, torch.full((3,), 20))[0]
        _, kinds, prior = bank(True, False)
        weights = prior.repeat(3, 1)
        weights[1, kinds != 2] = -torch.inf
        weights[2, kinds != 3] = -torch.inf
        r = dict(steps=steps, path=path, frames=torch.tensor([20, 31, 32]),
                 hit=torch.ones(3, dtype=torch.bool), reads=[dict(weights=weights)]*3)
        result = score((p, v, None), wall, r, 4, False)
        self.assertEqual(result["used"].tolist(), [0, 1, 1])
        self.assertEqual(result["retimed"].tolist(), [False, True, True])
        self.assertEqual(result["changed"].tolist(), [False, False, True])
        summary = summarize([result]*len(POLICIES), 2)
        row = summary["rows"][0]
        self.assertEqual((summary["n"], row["defer"], row["correct"], row["exact"]), (3, 1, 2, 1))

    def test_three_pushes_and_first_score(self):
        op, wall = exam(4, 40127, 3)
        results = [play(self.models, op, wall, i) for i in range(len(POLICIES))]
        for policy, r in enumerate(results):
            torch.testing.assert_close(r["path"][:, :16], results[0]["path"][:, :16])
            self.assertEqual([s["decided"] for s in r["steps"]], [0, 16, 48])
            for s in r["steps"]:
                self.assertLessEqual(float(s["action"].norm(dim=-1).max()), LIMIT+1e-5)
                allowed = {0, 4, 8, 12, 16} if policy >= 2 and s["decided"] else {0}
                self.assertTrue(set((s["at"]-s["decided"]).tolist()) <= allowed)
            inside = (r["path"]-op[2][:, None]).norm(dim=-1) <= 3
            for i, row in enumerate(inside.tolist()):
                end = next((t for t in range(3, 81) if all(row[t-3:t])), None)
                self.assertEqual(bool(r["hit"][i]), end is not None)
                self.assertEqual(int(r["frames"][i]), end or 80)
            demo = describe(r, policy)
            self.assertEqual(len(demo["path"]), demo["frames"])
            for step in demo["steps"]:
                self.assertLess(step["decided"], demo["frames"])
                if step["executed"]:
                    self.assertLess(step["at"], demo["frames"])
        torch.testing.assert_close(results[3]["path"], results[4]["path"])

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "显式开启 AMD GPU 推演复核")
    def test_gpu(self):
        rng = torch.Generator().manual_seed(4007)
        actions = (torch.rand(8, 16, 2, generator=rng)*1.8-.9).repeat(1, 5, 1)
        opening, wall = exam(8, 40907, 4)
        walls = torch.stack([exam(8, 40907, w)[1] for w in range(5)], 1)
        with closing(GPU()) as gpu:
            for start in (16, 48):
                cpu = forecast(*opening, walls, actions, 16, start, None)
                result = forecast(*opening, walls, actions, 16, start, gpu)
                torch.testing.assert_close(cpu[0], result[0], atol=.0001, rtol=.0001)
                torch.testing.assert_close(cpu[1:], result[1:])
                self.assertEqual(result[2].tolist(), [4*i for i in range(5) for _ in range(16)])
            cpu = play(self.models, opening, wall, 4)
            result = play(self.models, opening, wall, 4, gpu)
            for key in ("path", "frames", "kind"):
                torch.testing.assert_close(cpu[key], result[key])


if __name__ == "__main__":
    unittest.main()
