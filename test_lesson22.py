"""第二十二课。分离编辑、目标重放、反事实物理和评价指标。"""
import json
import os
import unittest

import torch

import lesson22 as lab
import lesson22_train as train
from lesson20_train import precise_gpu
from lesson21_world import openings
from lesson22_world import LABELS, physical, trials


class EditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.weights = torch.load(lab.WEIGHTS, map_location="cpu", weights_only=True)
        cls.opening = openings(3, 4512345)

    def test_requests_only_expose_requested_fields(self):
        self.assertEqual(len({train.EDIT_SEED, train.PROBE_SEED, train.TEST_SEED}), 3)
        self.assertTrue(torch.equal(lab.REQUESTS.sum(1), torch.tensor([1.] * 16 + [3.] * 120)))
        for task, (b, src, dst) in enumerate(trials(3)):
            before, after = LABELS[src], LABELS[dst]
            changed = before != after
            bits = lab.REQUESTS[lab.request(task, dst)].split(lab.FIELDS, 1)
            for i, part in enumerate(bits):
                if i == min(task, 2) or task == 4:
                    self.assertTrue(changed[:, i].all())
                    torch.testing.assert_close(part.argmax(1) + 1, after[:, i])
                else:
                    self.assertFalse(changed[:, i].any())
                    self.assertFalse(part.any())
            self.assertEqual(len(b), 72)

    def test_training_pairs(self):
        rows = train.pairs()
        for field, table in enumerate(rows):
            src, dst, cmd = table.T
            changed = LABELS[src] != LABELS[dst]
            if field < 3:
                self.assertTrue(changed[:, field].all())
                self.assertTrue((changed.sum(1) == 1).all())
            else:
                self.assertTrue((src == 0).all())
            self.assertTrue(torch.equal(lab.request(field if field < 3 else 4, dst), cmd))
        self.assertEqual(len(torch.cat(rows)[:, 2].unique()), len(lab.REQUESTS))

    def test_timing_and_implant_have_different_physical_futures(self):
        instant, delayed = train.timing_controls(self.opening)
        torch.testing.assert_close(instant[0], delayed[0])
        torch.testing.assert_close(instant[1][:, 5:], delayed[1][:, :-5])
        self.assertFalse(instant[1][:, :5].any())
        self.assertFalse(delayed[1][:, -5:].any())
        rows = trials(3)
        b, late, now = rows[2]
        self.assertTrue(torch.equal(rows[3][1], now))
        self.assertTrue(torch.equal(rows[3][2], late))
        neutral = physical(self.opening, b, rows[4][1])
        delayed = physical(self.opening, b, late)
        immediate = physical(self.opening, b, now)
        torch.testing.assert_close(delayed[:, :3], neutral[:, :3])
        self.assertTrue(((delayed[:, 3] - neutral[:, 3]).norm(dim=-1) > .01).all())
        self.assertTrue(((immediate[:, 0] - neutral[:, 0]).norm(dim=-1) > .01).all())
        torch.testing.assert_close(immediate, physical(self.opening, b, rows[4][2]))

    def test_scores_count_damage_and_repair_separately(self):
        dst = torch.tensor([5, 5])
        read = LABELS[dst].repeat(6, 1, 1)
        read[0, 1, 1] = 0
        read[1, 0, 1] = 0
        path = torch.zeros(6, 2, 4, 2)
        path[0, :, -1, 1] = 4
        truth = torch.zeros(2, 4, 2)
        path[2, 0, 0, 0] = 1
        path[2, 1, 0, 0] = -1
        scores = train.evaluate(0, read, path, dst, truth, truth - 1)
        self.assertEqual(scores[0]["keep"], .5)
        self.assertEqual(scores[1]["keep"], .5)
        self.assertEqual(scores[1]["safe"], 0.)
        self.assertEqual(scores[0]["err"], 0.)
        self.assertEqual(scores[0]["ade"], 1.)
        self.assertEqual(scores[1]["win"], 1.)
        self.assertEqual(scores[1]["joint"], .5)
        self.assertEqual(scores[2]["aligned"], .5)
        self.assertIsNone(train.evaluate(4, read, path, dst, path[0], truth)[0]["safe"])

    @torch.no_grad()
    def check_paths(self, device):
        encoder = lab.frozen_encoder()[0].to(device)
        base, pos = lab.blank(encoder, self.opening, device)
        for net, saved in zip(lab.load_grus(device), self.weights, strict=True):
            self.assertFalse(any(p.requires_grad for p in net.parameters()))
            models = [lab.editor().to(device) for _ in saved["editors"]]
            for m, weights in zip(models, saved["editors"], strict=True):
                m.load_state_dict(weights)
            probe = lab.reader().to(device)
            probe.load_state_dict(saved["reader"])
            h = lab.bank(net, base)
            for t, (b, src, dst) in enumerate(trials(3)):
                index = b.to(device)
                args = (models, saved["means"].to(device), h[index, src], lab.request(t, dst).to(device))
                states = lab.conditions(*args, h[index, dst])
                # 污染参照支路，任何真实编辑都不应改变。
                fake = lab.conditions(*args, torch.full_like(states[-1], float("nan")))
                torch.testing.assert_close(states[:-1], fake[:-1])
                reads, paths = lab.predict(net, encoder, probe, states, base[index, -1], pos[index])
                for k, ids in ((0, src), (-1, dst)):
                    direction, power, age = LABELS[ids].T
                    ix = torch.stack((b, direction - 1, power - 1, age))
                    x = base[index] if not ids.any() else lab.schedule(base, ix)
                    torch.testing.assert_close(x[:, -1], base[index, -1])
                    first = pos[index] + net(x)[1][:, -1]
                    torch.testing.assert_close(first, paths[k, :, 0], atol=2e-5, rtol=1e-5)
                self.assertTrue(paths.isfinite().all())
                self.assertEqual(reads.shape, (6, len(b), 3))

    def test_cpu_branches(self):
        self.check_paths("cpu")

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_branches(self):
        with precise_gpu():
            self.check_paths("cuda")

    @torch.no_grad()
    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_report(self):
        data = json.loads((lab.RUNS / "lesson22.json").read_text("utf8"))
        with precise_gpu():
            enc = lab.frozen_encoder()[0].cuda()
            opening = openings(train.TEST, train.TEST_SEED)
            base, pos = lab.blank(enc, opening, "cuda")
            for net, saved, group in zip(lab.load_grus("cuda"), self.weights, data["groups"], strict=True):
                models, probe = [lab.editor().cuda() for _ in saved["editors"]], lab.reader().cuda()
                for model, weights in zip(models, saved["editors"], strict=True):
                    model.load_state_dict(weights)
                probe.load_state_dict(saved["reader"])
                args = net, enc, probe, models, saved["means"].cuda(), opening
                scores = train.exam(*args, base, pos)
                controls = train.timing_check(*args, "cuda")
                for actual, expected in [(scores, group["scores"]), (controls["instant"], group["timing"]["instant"]),
                                         (controls["delayed"], group["timing"]["delayed"])]:
                    for row, stored in zip(actual, expected, strict=True):
                        for method, ref in zip(row, stored, strict=True):
                            for key, value in method.items():
                                self.assertAlmostEqual(value, ref[key], delta=.002)

    def test_replay(self):
        data = json.loads((lab.RUNS / "lesson22.json").read_text("utf8"))
        current = lab.run_experiment(data["seed"])
        self.assertEqual(data["testSeed"], train.TEST_SEED)
        self.assertEqual(len(current["groups"]), 2)
        for a, b in zip(data["groups"], current["groups"], strict=True):
            for trial, replay in zip(a["examples"], b["examples"], strict=True):
                self.assertEqual(len(trial["states"]), 6)
                for x, y in zip(trial["states"], replay["states"], strict=True):
                    self.assertEqual(x["read"], y["read"])
                    torch.testing.assert_close(torch.tensor(x["path"]), torch.tensor(y["path"]))


if __name__ == "__main__":
    unittest.main()
