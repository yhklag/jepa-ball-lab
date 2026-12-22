"""第二十一课。检查配对、因果切点、原模型重放、读出与交换对照。"""
import json
import os
import unittest

import torch

import lesson21 as lab
import lesson21_train as train
from lesson20_world import scenes
from lesson21_world import LAST, grid, openings, outcome, pushes


class TransplantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data = json.loads((lab.RUNS / "lesson21.json").read_text("utf8"))
        cls.weights = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)
        cls.encoder = lab.frozen_encoder()[0]
        cls.opening = openings(4, 3210002)
        cls.base, cls.pos = lab.blank(cls.encoder, cls.opening, "cpu")

    def test_same_physics_before_release(self):
        xy, u, _ = self.opening
        self.assertEqual(xy.shape, (4, 32, 2))
        self.assertFalse(u[:, 17:].any())
        for delay in lab.DELAYS:
            ix = grid(len(xy), [delay])
            x = lab.schedule(self.base, ix)
            self.assertTrue(torch.equal(x[..., :-2], self.base[ix[0], :, :-2]))
            change = (x[..., -2:] != u[ix[0]]).any(-1)
            self.assertTrue(change[:, LAST - delay].all())
            self.assertTrue((change.sum(-1) == 1).all())
            self.assertTrue(torch.equal(x[:, lab.CUT + 1:], self.base[ix[0], lab.CUT + 1:]))
            self.assertTrue(torch.equal(outcome(self.opening, ix), outcome(self.opening, grid(4, [5]))))
            force = pushes(ix[1], ix[2]).view(4, 8, 3, 2)
            torch.testing.assert_close(force, -force.roll(4, 1))
        self.assertNotEqual(train.FIT_SEED, train.TEST_SEED)

    def test_strength_control(self):
        xy, fixed = scenes(128, 210010)
        changed, varied = scenes(128, 210010, varied=True)
        torch.testing.assert_close(xy[:, 0], changed[:, 0])
        torch.testing.assert_close(torch.nn.functional.normalize(fixed, dim=-1),
                                   torch.nn.functional.normalize(varied, dim=-1))
        self.assertEqual(set((varied.norm(dim=-1) * 1000).round().long().flatten().tolist()),
                         {0, 675, 1350, 2025})

    def test_matched_sensitivity(self):
        ix = grid(2, train.FAMILIAR)
        h = torch.zeros(ix.size(1), 100)
        h[:, [3, 25, 80]] = ix[1:].T.float()
        top, _ = train.select(h)
        self.assertEqual(top[:, 0].tolist(), [3, 25, 80])

    def test_local_and_random_masks(self):
        top = torch.tensor(self.data["groups"][0]["top"])
        mask = lab.masks(top, "cpu")
        self.assertEqual(len(mask.unique(dim=0)), lab.RANDOM_N + 1)
        self.assertTrue((mask.sum(1) == 10).all())
        self.assertTrue(mask[0, top[0]].all())
        h = torch.arange(200).view(2, 100)
        neutral = torch.full_like(h, -1)
        partner = torch.tensor([1, 0])
        original, erase, blank, swap, full = lab.intervene(h, neutral, partner, mask).split(
            [1, len(mask), 1, len(mask), 1])
        self.assertTrue(torch.equal(original[0], h))
        self.assertTrue(torch.equal(blank[0], neutral))
        self.assertTrue(torch.equal(full[0], h.flip(0)))
        for i, select in enumerate(mask):
            self.assertTrue(torch.equal(erase[i, :, select], neutral[:, select]))
            self.assertTrue(torch.equal(swap[i, :, select], h.flip(0)[:, select]))
            for result in (swap, erase):
                self.assertTrue(torch.equal(result[i, :, ~select], h[:, ~select]))

    @torch.no_grad()
    def check_swap(self, device):
        base, pos = self.base.to(device), self.pos.to(device)
        for i, group in enumerate(self.data["groups"]):
            m = lab.frozen_gru(self.weights["varied"] if i else None).to(device)
            self.assertFalse(any(p.requires_grad for p in m.parameters()))
            mask = lab.masks(torch.tensor(group["top"]), device)
            partner = torch.arange(96, device=device).view(4, 8, 3).roll(4, 1).flatten()
            with self.assertRaises(ValueError):
                lab.case(m, base, pos, grid(4, [2]), partner, mask)
            for lag in lab.DELAYS:
                ix = grid(4, [lag])
                x = lab.schedule(base, ix)
                _, hidden, pred = lab.case(m, base, pos, ix, partner, mask)
                center = pos[ix[0].to(device)]
                ref = center + m(x)[1][:, -1]
                no_push = (pos + m(base)[1][:, -1])[ix[0].to(device)]
                torch.testing.assert_close(pred[0], ref, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(pred[lab.RANDOM_N + 2], no_push, atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(pred[-1], ref[partner], atol=2e-5, rtol=1e-5)
                torch.testing.assert_close(hidden[-1], hidden[0, partner], atol=2e-5, rtol=1e-5)

    def test_cpu_replay(self):
        self.check_swap("cpu")
        saved = self.data
        current = lab.run_experiment(saved["seed"])
        for a, b in zip(saved["groups"], current["groups"], strict=True):
            for before, after in zip(a["examples"], b["examples"], strict=True):
                self.assertEqual(len(before["states"]), len(lab.MODES))
                for left, right in zip(before["states"], after["states"], strict=True):
                    torch.testing.assert_close(torch.tensor(left["pred"]), torch.tensor(right["pred"]))
                    self.assertEqual([p[:2] for p in left["decoded"]], [p[:2] for p in right["decoded"]])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_transplant(self):
        with train.precise_gpu():
            self.check_swap("cuda")


if __name__ == "__main__":
    unittest.main()
