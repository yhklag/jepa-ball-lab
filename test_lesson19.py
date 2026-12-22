import json
import os
import unittest

import torch

import lesson18
import lesson19 as lab
from lesson19 import COMMANDS, MENU, old, world


class ClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_lock_and_accumulation(self):
        result = lab.run_experiment(2)
        first = result["rounds"][0]
        original = lesson18.run_experiment(2)["rounds"][0]
        torch.testing.assert_close(torch.tensor(first["actual"][:15]), torch.tensor(original["actual"]))
        self.assertEqual((first["visibleAt"], first["side"], first["band"]), (13, "左", 7))
        self.assertEqual(first["actualEffect"], [9])
        _, secret = world.scenes(1, 2)
        paths, _ = world.play(secret, COMMANDS[[0, 32]])
        # 第 4、7 帧各推 1.2 和第 4 帧推 2.4，在解锁时完全等价。
        torch.testing.assert_close(paths[:, 0], paths[:, 1])
        torch.testing.assert_close(paths[:, :, 3:9], paths[:, :, 3:4].expand(-1, -1, 6, -1))
        self.assertTrue(result["rounds"][-1]["match"])

    def test_delayed_commands_and_equal_history_prefix(self):
        _, secret = world.scenes(1, 6)
        cmd = torch.zeros(3, lab.LAST + 1, 2)
        cmd[0, 4, 0] = 2.4
        cmd[2, -1, 0] = 2.4
        path, due = world.play(secret, cmd)
        self.assertEqual(due[0, [4, 7, 22]].tolist(), [7, 10, 25])
        torch.testing.assert_close(path[0, 0, :7], path[0, 1, :7])
        torch.testing.assert_close(path[0, 1], path[0, 2])
        gap = (path[0, 0, 7] - path[0, 1, 7]).norm()
        self.assertGreater(float(gap), 2.)
        self.assertAlmostEqual(lab.history_pair()["floor"], float(gap) / 2)
        final = lab.run_experiment(6)["rounds"][-1]
        self.assertEqual(final["estimate"]["frames"], 3)
        self.assertFalse(final["match"])

    def test_period_phase_and_conserved_effort(self):
        inputs = lab.candidate_inputs(torch.zeros_like(COMMANDS[:1]))[0]
        for j, (kind, p, phase) in enumerate(lab.CLOCKS.tolist()):
            if kind == 3:
                wind = inputs[j, 4:, 1]
                torch.testing.assert_close(wind[p:], wind[:-p], atol=2e-6, rtol=1e-5)
                self.assertAlmostEqual(float(wind[(-phase) % p]), .45, places=5)
        torch.testing.assert_close(COMMANDS.norm(dim=-1).sum(-1), torch.full((len(COMMANDS),), 2.4))
        self.assertEqual(len(COMMANDS.flatten(1).unique(dim=0)), MENU + 4)
        torch.testing.assert_close(lab.PRIOR @ lab.MEMBERS, torch.full((4,), .25))

    def test_held_out_paths_and_later_measurements_cannot_change_design(self):
        views, secret = world.scenes(4, 540)
        paths = lab.imagine(views)
        p = lab.likelihood(paths)
        paths[:, MENU:] = float("nan")
        torch.testing.assert_close(lab.likelihood(paths), p)
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        actual, _ = world.play(secret, COMMANDS)
        answers = old.camera(actual).clone()
        answers[:, MENU:] = -1
        i = torch.arange(len(answers))
        traces = []
        for flip in (False, True):
            calls = []

            def observe(choice):
                self.assertTrue((choice < MENU).all())
                calls.append(choice)
                reading = answers[i, choice]
                return (reading + 1) % (lab.UNSEEN + 1) if flip and len(calls) == 3 else reading

            trace = lab.design(p, observe)
            self.assertEqual(len(calls), 3)
            self.assertTrue((torch.stack(calls).sort(0).values.diff(dim=0) > 0).all())
            traces.append(trace)
        for a, b in zip(*traces, strict=True):
            torch.testing.assert_close(a["before"], b["before"])
            torch.testing.assert_close(a["choice"], b["choice"])
        self.assertFalse(torch.equal(a["reading"], b["reading"]))

    def test_camera_and_saved_replay(self):
        paths = torch.full((1, 2, lab.LAST + 1, 2), 16.)
        paths[0, 0, -1] = torch.tensor([24., 30.])
        self.assertEqual(old.camera(paths).tolist(), [[303, 304]])
        saved = json.loads((lab.RUNS / "lesson19.json").read_text("utf8"))
        current = lab.run_experiment(2)
        for a, b in zip(saved["rounds"], current["rounds"], strict=True):
            self.assertEqual(a["pushes"], b["pushes"])
            self.assertEqual(a["estimate"], b["estimate"])
            self.assertEqual(a["match"], b["match"])
        for seed in (2, 4, 5, 6):
            data = lab.run_experiment(seed)
            prev, check = data["rounds"][-2:]
            self.assertEqual(check["prior"], prev["estimate"])
            self.assertEqual(check["estimate"], prev["estimate"])
            self.assertEqual(check["belief"], prev["belief"])
            self.assertEqual(check["estimate"], data["truth"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_candidates_and_camera(self):
        views, _ = world.scenes(16, 1830051)
        cpu = lab.imagine(views)
        gpu = lab.imagine(views, "cuda")
        self.assertTrue(gpu.is_cuda)
        torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(lab.likelihood(gpu).cpu(), lab.likelihood(cpu), atol=1e-4, rtol=1e-5)
        self.assertEqual(lab.predictor("cpu")[0].weight.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
