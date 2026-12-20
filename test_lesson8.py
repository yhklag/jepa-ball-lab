"""第八课的开场隔离、报警时序和一致误判。"""

import unittest
from unittest.mock import patch

import torch

from lesson3 import generator
from lesson5 import history, openings
from lesson8 import consensus_miss, forecast, monitor, summarize, trial, world
from physics import FUTURE, render, rollout


class LessonEightTests(unittest.TestCase):
    def test_delayed_gravity(self):
        pos, vel = openings(8, generator(84001))
        clean = trial(pos, vel, None, 0., 0)
        with patch("lesson8.forecast", wraps=forecast) as observed:
            delayed = trial(pos, vel, None, .2, 4)
        observed.assert_called_once()
        images, = observed.call_args.args
        torch.testing.assert_close(images, render(history(pos, vel)))
        for key in ("past", "novelty", "spread", "paths", "latent"):
            torch.testing.assert_close(delayed[key], clean[key])
        for key in ("actual", "residual"):
            torch.testing.assert_close(delayed[key][:, :4], clean[key][:, :4])
        delta = delayed["actual"][:, 4] - clean["actual"][:, 4]
        torch.testing.assert_close(delta, torch.tensor([0., .2]).expand_as(delta))

    @torch.no_grad()
    def test_monitor_is_causal(self):
        r = trial(*openings(3, generator(84002)), None, .2, 4)
        images = render(r["actual"])
        for t in range(FUTURE):
            prefix = monitor(r["latent"], images[:, :t+1])
            single = monitor(r["latent"][:, t:t+1], images[:, t:t+1])
            torch.testing.assert_close(prefix, r["residual"][:, :t+1])
            torch.testing.assert_close(single, prefix[:, -1:])

    def test_no_gravity_matches_bounces(self):
        pos = torch.tensor([[11., 15.], [21., 20.]])
        vel = torch.tensor([[-2.8, 0.], [1.5, 1.8]])
        expected = rollout(pos, vel, FUTURE + 1)[:, 1:]
        torch.testing.assert_close(world(pos, vel, 0., 0), expected, atol=2e-5, rtol=1e-6)

    def test_consensus_requires_five_misses_and_low_spread(self):
        r = dict(spread=torch.tensor([.2, .1, .4]),
                 member_err=torch.tensor([[4.] * 5, [4.] * 4 + [3.], [4.] * 5]))
        self.assertEqual(consensus_miss(r, .2).tolist(), [True, False, False])

    def test_held_out_false_alarms(self):
        r = trial(*openings(256, generator(84003)), None, 0., 0)
        levels = summarize(r)["levels"]
        for key in ("novelty", "spread", "residual"):
            self.assertLessEqual(levels[99][key], levels[95][key])
            self.assertLessEqual(levels[95][key], levels[90][key])
            self.assertLess(levels[95][key] / 256, .15)


if __name__ == "__main__":
    unittest.main()
