"""第66课。用手算和小型反例验证有条件的救援概率。"""
import unittest

import torch

import lesson64_value as trials
import lesson66_value as value


class Rescue(unittest.TestCase):
    def test_old_input_does_not_depend_on_first_challenger(self):
        g = torch.Generator().manual_seed(123)
        x = torch.randn(2, 9, 44, generator=g)
        x[:, :, :16] = x[:, :1, :16].clone()
        ref = {k: torch.rand(2, 9, generator=g) for k in ("normal", "same", "rank")}
        ref.update(caps=torch.rand(2, 9, 3, generator=g), conditional=torch.rand(2, 9, 9, generator=g))
        draws = torch.rand(2, 8, generator=g)
        stress = torch.rand(2, 6, 8, generator=g)
        original = None
        for j in (1, 0, 3):
            routes = torch.tensor([[0, j, 2, 4, 5, 6]]*2)
            pair = trials.paired(dict(x=x), ref, routes, stress, draws)
            actual = value.old_input(pair)
            torch.testing.assert_close(actual[..., :44], x[:, :1].expand(-1, 8, -1))
            torch.testing.assert_close(actual[..., -2], draws)
            torch.testing.assert_close(actual[..., -1], stress[:, 0])
            if original is not None:
                torch.testing.assert_close(original, actual)
            original = actual

    def test_training_by_failure_type_and_excluding_zero(self):
        actual = torch.tensor([[[0, 1], [0, 1], [1, 0]], [[0, 1], [1, 1], [0, 0]]], dtype=torch.bool)
        d = dict(routes=torch.tensor([[0, 0, 1], [0, 1, 2]]), x=torch.zeros(2, 2, 2, 108),
                 real=actual, normal=torch.tensor([[0, 1, 1], [1, 0, 0]], dtype=torch.bool))
        parts = value.samples(d, torch.arange(2))
        for k, y in dict(fail=[1, 0, 1, 0], fragile=[0, 1], bothSave=[1], capSave=[1, 0],
                         pooled=[1, 1, 0], harm=[1, 0, 1]).items():
            self.assertEqual(parts[k][1].flatten().tolist(), y)

    def test_joint_before_average(self):
        def pair(x, y):
            return torch.tensor([[[[float(x), float(y)]]]])

        # 第一轮肯定失败且正常也输，第二轮失败概率一半且仅限幅输。
        m = value.mix(pair(1, .5), pair(0, 1), pair(0, .4), pair(1, 0), pair(1, .4), pair(1, .2), .5)
        for k, v in dict(fail=.75, fragile=1/3, bothSave=1., capSave=.4, harm=.2,
                         rescue=.6, spoil=.05, gain=.55, weight=.5, pooledGain=.05, flatGain=-.2).items():
            self.assertAlmostEqual(m[k].item(), v, places=6)

    def test_empty_condition_and_round_order(self):
        shape = (2, 3, 1, 2)
        z = torch.zeros(shape)
        one = torch.ones(shape)
        for f, b in ((z, z), (one, one), (one, z)):
            a = value.mix(f, b, one, one, one, one, .8)
            self.assertTrue(all(t.isfinite().all() for t in a.values()))
            self.assertEqual(float(a["gain"].mean()), 2*float(f.mean())-1)
        args = [torch.rand(shape) for _ in range(6)]
        a = value.mix(*args, .7)
        b = value.mix(*(t.flip(-1) for t in args), .7)
        for k in a:
            torch.testing.assert_close(a[k], b[k])

    def test_less_protection_at_higher_risk_ties_stay(self):
        scores = dict(gain=torch.tensor([[0., .125, .125]]*3), weight=torch.tensor([2., 1., .5]))
        fixed, dyn = value.protect(scores, torch.zeros(3, 3), dict(penalty=0, fee=.125))
        self.assertEqual(fixed.argmax(1).tolist(), [0, 0, 0])
        self.assertEqual(dyn.argmax(1).tolist(), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
