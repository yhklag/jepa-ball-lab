"""第十一课的切换、信息时序与旧模型调用。"""

import unittest
from unittest.mock import patch

import torch

import lesson11 as lab
from physics import CONTEXT, render


class LessonElevenTests(unittest.TestCase):
    def test_schedule_repeats_without_adjacent_duplicates(self):
        rules, visits = lab.schedule(11001)
        self.assertEqual((rules, visits), lab.schedule(11001))
        names = [name for name, _ in visits]
        self.assertNotEqual(names, [name for name, _ in lab.schedule(11002)[1]])
        self.assertTrue(all(a != b for a, b in zip(names, names[1:])))
        self.assertGreater(len(names), len(rules))
        for i in range(0, len(names), len(rules)):
            self.assertCountEqual(names[i:i + len(rules)], rules.keys())

    def test_same_history_different_future(self):
        encoder, probe = lab.frozen_encoder()
        pos, vel = torch.tensor([[23., 12.]]), torch.tensor([[1.2, .1]])
        elastic, _ = lab.rollout(pos, vel)
        damped, _ = lab.rollout(pos, vel, restitution=.3)
        self.assertTrue(torch.equal(elastic[:, :CONTEXT], damped[:, :CONTEXT]))
        self.assertFalse(torch.equal(elastic, damped))
        # 固定第二个候选答案，让两种未来各有不同的胜者。
        candidate = encoder.encode(render(damped[:, CONTEXT:]))

        def trial(last):
            bank = lab.Memory(encoder, reference=.05)
            bank.nets.append(lambda _: candidate)
            bank.references.append(.05)
            first, second = lab.simulate(encoder, probe, bank, [elastic, last])
            self.assertEqual(first["next"], second["chosen"])
            return second

        a, b = trial(elastic), trial(damped)
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertEqual(a["paths"], b["paths"])
        self.assertNotEqual(a["next"], b["next"])

    @patch.object(lab, "FIT", 3)
    def test_new_memory_freezes_and_switches_on_next_batch(self):
        encoder, _ = lab.frozen_encoder()
        initial = {k: v.clone() for k, v in encoder.state_dict().items()}
        xy, _ = lab.rollout(torch.tensor([[8., 10.]]), torch.tensor([[1., .5]]))
        history = encoder.encode(render(xy[:, :CONTEXT]))
        bank = lab.Memory(encoder, reference=.05)
        target = encoder.forecast(history) + 2
        for _ in range(lab.WINDOW + lab.FIT):
            _, guesses = bank.predict(history)
            bank.observe(guesses, target)
        self.assertEqual(len(bank.nets), 2)
        self.assertIsNone(bank.optimizer)
        self.assertTrue(all(not p.requires_grad for p in bank.nets[1].parameters()))
        saved = {k: v.clone() for k, v in bank.nets[1].state_dict().items()}
        # 交替让某个模型完全预测正确，刚揭晓的答案只能改变下一批的选择。
        previous = 1
        for winner in [0, 1] * lab.WINDOW:
            chosen, guesses = bank.predict(history)
            self.assertEqual(chosen, previous)
            self.assertFalse(torch.equal(guesses[0], guesses[1]))
            bank.observe(guesses, guesses[winner])
            previous = winner
        self.assertEqual(len(bank.nets), 2)
        torch.testing.assert_close(bank.nets[1].state_dict(), saved, atol=0, rtol=0)
        torch.testing.assert_close(encoder.state_dict(), initial, atol=0, rtol=0)

    @patch.object(lab, "FIT", 2)
    def test_only_previously_frozen_pure_models_count(self):
        visits = [("force", 1), ("wall", 2), ("force", 3), ("wall", 1), ("force", 2)]
        # 1 号跨界学成。2 号在第三段中途学完，直到第五段才能记为旧记忆。
        choices = [(1, True), (1, True), (1, False), (2, True), (2, True),
                   (2, False), (1, False), (1, False), (2, False)]
        rows = [dict(chosen=k, fitting=fit, single=1., memory=1.) for k, fit in choices]
        slots, segments = lab.evaluate(visits, rows)
        self.assertEqual(slots[1]["world"], "cross")
        self.assertEqual([r["hit"] for r in rows], [False] * 8 + [True])
        self.assertEqual([s["returning"] for s in segments], [False, False, True, True, True])
        self.assertIsNone(segments[2]["delay"])
        self.assertEqual(segments[-1]["delay"], 1)
        self.assertEqual(segments[-1]["updates"], 0)


if __name__ == "__main__":
    unittest.main()
