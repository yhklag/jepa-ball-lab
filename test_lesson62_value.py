"""第62课。只在需要时付出额外推演成本，单独验证纠偏和退路。"""
import unittest
from unittest.mock import patch

import torch

import lesson62_value as v


class Search(unittest.TestCase):
    def test_tied_and_disputed_trials(self):
        clear = torch.zeros(1, 5, 8)
        clear[:, 0] = 1
        split = clear.clone()
        split[:, :2, 4:] = 1-split[:, :2, 4:]
        self.assertEqual(v.uncertainty(clear).item(), 0.)
        self.assertEqual(v.uncertainty(split).item(), .25)
        self.assertAlmostEqual(v.uncertainty(torch.ones_like(clear)).item(), 5/6, places=6)
        clear[:, 3:] = 7
        self.assertEqual(v.uncertainty(clear).item(), 0.)

    def test_only_expanded_rows_called(self):
        pool = torch.randn(4, 2, 3)
        ratios = torch.rand(4, 8)
        expand = torch.tensor([True, False, True, False])
        pos = torch.randn(4, 2)
        state = {k: pos for k in ("prob", "weights", "x", "located")}
        image = torch.zeros(4, 1, 32, 32)
        scene = (None, None, pos, pos, image, None, [state], None, [pos], None, pos)
        with patch.object(v, "pressure", return_value=torch.ones(2, 2, 8)) as simulate:
            empty = v.extend(scene, pool, ratios, expand & False, None)
            simulate.assert_not_called()
            self.assertFalse(empty.any())
            more = v.extend(scene, pool, ratios, expand, None)
            simulate.assert_called_once()
            selected, submitted, trials, _ = simulate.call_args.args
            self.assertTrue(torch.equal(selected[2], pos[expand]))
            self.assertTrue(torch.equal(submitted, pool[expand]))
            self.assertTrue(torch.equal(trials, ratios[expand]))
            self.assertFalse(more[~expand].any())
            self.assertTrue(more[expand].all())

    def test_signed_residual_and_net_labels(self):
        y = torch.randint(2, (41, 6, 3)).bool()
        raw = torch.rand(41, 6, 3)
        coded = v.residual_labels(dict(y=y, raw=raw))
        torch.testing.assert_close(raw+2*coded-1, y.float())
        gain, loss = v.targets(y).chunk(2, 2)
        torch.testing.assert_close(gain-loss, y[:, 1:].float()-y[:, :1].float())

    def test_condition_specific_reversal(self):
        y = torch.tensor([[[.0, .0, .0], [.9, .0, .0], [.0, .6, .0]]])
        info = dict(nets=y, raw=y, corrected=y)
        self.assertEqual(v.values(info, False, False).argmax(1).item(), 1)
        self.assertEqual(v.values(info, False, True).argmax(1).item(), 2)

    def test_safety_reuses_open_zero_and_refuses_equal_gain(self):
        base = torch.tensor([[3, 1, 4, 0, 2, 5, 6, 7, 8]]).expand(2, -1)
        score = torch.tensor([[0., .5, 0., .4, .9, .25]]).expand(2, -1)
        (_, order), proposal, edge = v.guarded(score, base, torch.tensor([False, True]), .25)
        self.assertEqual(proposal.tolist(), [1, 2])
        self.assertEqual(order[:, 0].tolist(), [0, 2])
        torch.testing.assert_close(edge, torch.tensor([.25, .5]))
        self.assertTrue((order.sort(1).values == torch.arange(9)).all())


if __name__ == "__main__":
    unittest.main()
