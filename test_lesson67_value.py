"""第67课。小型反例核验机会分类、许可范围和自适应开池。"""
import unittest
from unittest.mock import patch

import torch

import lesson67_value as value


class Opportunity(unittest.TestCase):
    def setUp(self):
        self.menu = torch.tensor([[1, 2, 3]]*5)
        self.valid = torch.tensor([8, 8, 8, 8, 9])
        self.local, self.full = value.masks(self.menu, self.valid)
        self.cap = torch.zeros(5, 9, dtype=torch.bool)
        self.cap[0, [0, 3]] = True
        self.cap[1, [1, 4]] = True
        self.cap[2, 4] = True
        self.cap[3:, 8] = True

    def test_four_events_are_exclusive(self):
        y = value.events(self.cap, self.local, self.full)
        self.assertTrue((y.sum(1) == 1).all())
        self.assertEqual(y.int().argmax(1).tolist(), [0, 1, 2, 3, 2])

    def test_unique_is_relative_to_the_menu(self):
        x = torch.zeros(5, 9, 29)
        d = dict(x=x, localX=x, local=self.local, full=self.full, cap=self.cap,
                 normal=~self.cap, fail=torch.ones(5))
        samples = value.samples(d, torch.arange(5))
        # 第2局原名单唯一，全池有两条。第3、5局只有全池有解，第4局8号未放行。
        self.assertEqual(int(samples["solo"][1].sum()), 3)
        self.assertEqual(len(samples["solo"][1]), 3+7+8)
        self.assertEqual(int(samples["win"][1].sum()), 5)
        self.assertEqual(len(samples["harm"][0]), 3+7)
        self.assertEqual(len(samples["risk"][0]), 15+36)

    def test_no_outside_feature_in_opportunity_input(self):
        x = torch.randn(5, 9, 40)
        changed = x.clone()
        changed[:, 4:] += 30
        f = torch.zeros(5)
        self.assertTrue(torch.equal(value.context(x, self.local, f), value.context(changed, self.local, f)))
        self.assertTrue(torch.equal(value.paired(x, self.local)[self.local],
                                    value.paired(changed, self.local)[self.local]))

    def test_independent_gates(self):
        p = dict(chance=torch.tensor([.2, .2, .5, .25]), outside=torch.tensor([.1, .4, .2, .05]),
                 priority=torch.tensor([.08, .32, .10, .0375]))
        reopen, chance, use = value.gate(p, dict(chanceCut=.25, openCut=.10))
        self.assertEqual(reopen.tolist(), [False, True, False, False])
        torch.testing.assert_close(chance, torch.tensor([.2, .6, .5, .25]))
        self.assertEqual(use.tolist(), [False, True, True, False])

    def test_closed_rows_need_no_search(self):
        with patch.object(value, "pressure", side_effect=AssertionError):
            s = value.search((), dict(stress=torch.zeros(1)), torch.empty(0, dtype=torch.long), None)
            self.assertEqual(s.shape, (0, 9, 8))

    def test_forbidden_winner_and_tie(self):
        x = self.cap.float()
        _, order = value.rank(x, self.full, torch.ones(5, dtype=torch.bool), guarded=True)
        self.assertEqual(order[:, 0].tolist(), [3, 1, 4, 0, 8])
        _, order = value.rank(x, self.local, torch.zeros(5, dtype=torch.bool))
        self.assertTrue((order[:, 0] == 0).all())
        self.assertTrue((order[:, 1:4] <= 3).all())


if __name__ == "__main__":
    unittest.main()
