"""第65课小型手算反例。"""
import unittest

import torch

import lesson65_value as value


class Decomposition(unittest.TestCase):
    def test_conditional_training_excludes_both_wins_and_both_losses(self):
        # 0号和1号依次同输、1号赢、0号赢、同赢。第二份0号不能作为挑战者。
        old = [0, 0, 1, 1]
        data = dict(x=torch.zeros(1, 2, 4, 3), routes=torch.tensor([[0, 0, 1]]),
                    real=torch.tensor([[old, old, [0, 1, 0, 1]]], dtype=torch.bool),
                    normal=torch.tensor([[True, False]]))
        (_, full), (x, winners) = value.samples(data, torch.arange(1))
        self.assertEqual(full[:, 0].tolist(), [[.5, 0, 1], [1, 1, 1], [0, 1, 1], [.5, 0, 1]])
        self.assertEqual(len(x), 2)
        self.assertEqual(winners.flatten().tolist(), [1., 0.])

    def test_weighted_conditional_probability(self):
        # 两轮等权，第一轮九成机会改变输赢且会赢，第二轮一成且会输。
        p = torch.tensor([[[[.9, .1], [0., 0.]]]])
        q = torch.tensor([[[[1., 0.], [1., 1.]]]])
        flip, win, net = value.pool_means(p, q)
        torch.testing.assert_close(flip, torch.tensor([[.5, 0.]]))
        torch.testing.assert_close(win, torch.tensor([[.9, .5]]))
        torch.testing.assert_close(net, torch.tensor([[.4, 0.]]))
        torch.testing.assert_close(net, (p*(2*q-1)).mean((0, 3)))

    def test_complementary_gain(self):
        # 2号总在1号赢的那一轮得分。3号可以补齐另一轮。旧计划重复出现时剔除两处。
        routes = torch.tensor([[0, 0, 1, 2, 3, 4]])
        diff = torch.tensor([[[[0., 0.], [0., 0.], [.8, 0.], [.7, 0.], [0., .6], [0., 0.]]]])
        fixed, diverse = value.menus(routes, diff)
        self.assertEqual(fixed.tolist(), [[1, 2, 3]])
        self.assertEqual(diverse.tolist(), [[1, 3, 2]])
        self.assertEqual(value.by_id(diff.mean((1, 3)), routes)[0, 0], 0)

    def test_negative_candidates_retained(self):
        routes = torch.tensor([[0, 5, 4, 3, 2, 1]])
        diff = torch.tensor([0., -.5, -.2, -.1, -.2, -.6]).view(1, 1, 6, 1)
        for picks in value.menus(routes, diff):
            self.assertEqual(picks.tolist(), [[3, 4, 2]])

    def test_choose_backup_or_retain_zero(self):
        routes = torch.tensor([[1, 4, 3]]).expand(4, -1)
        fallback = torch.arange(9).expand(4, -1)
        net, risk = torch.zeros(4, 9), torch.zeros(4, 9)
        net[:, 7] = 1.  # 没进名单的路线不可选。
        net[:, 1] = .25
        net[0, 4] = net[1, 3] = .2
        risk[:3, 1] = .5
        rule = dict(penalty=.5, fee=0.)
        utility = value.utility(dict(net=net, risk=risk), rule)
        scores, order = value.rank(utility, routes, fallback)
        self.assertEqual(order[:, 0].tolist(), [4, 3, 0, 1])
        self.assertTrue(torch.equal(order.sort(1).values, fallback))
        self.assertTrue((scores.gather(1, order).diff(dim=1) <= 0).all())


if __name__ == "__main__":
    unittest.main()
