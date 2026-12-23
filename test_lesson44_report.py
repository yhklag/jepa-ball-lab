"""第四十四课。用手算样本验证同局对照和跨环境分母。"""
import json
import unittest

import torch

from lesson44_report import merge_all, summary


def sample(world, truth, kind, hits, strict):
    hit = torch.tensor(hits, dtype=torch.bool)
    passed = torch.tensor(strict, dtype=torch.bool)
    reward = .85*passed+.15*hit
    actual = reward.amax(1, keepdim=True)-reward
    data = dict(kind=torch.tensor(kind), truth=torch.tensor(truth)[:, None].expand_as(hit),
                hit=hit, strict=passed, reward=reward, regret=actual)
    old = dict(choice=torch.zeros(len(truth), dtype=torch.long), regret=torch.zeros_like(actual),
               weight=torch.full((len(truth),), .5))
    new = dict(old, choice=torch.tensor([2, 1, 0][:len(truth)]), regret=actual)
    return summary(world, data, [old, new, new, new])


def pause():
    return sample(4, [4, 4, 4], [[4, 2, 4], [-1, 3, 1], [4, 4, 4]],
                  [[0, 1, 1], [0, 1, 0], [1, 1, 1]], [[1, 0, 1], [0, 0, 0], [1, 1, 1]])


class Lesson44Report(unittest.TestCase):
    def test_chosen_regret_vs_all_route_error(self):
        data = pause()
        old, new = data["rows"][:2]
        # 首组实际选择的后悔为 .15、.15、0，三条路线的误差总计 1.30。
        self.assertAlmostEqual(old["meanRegret"], .1)
        self.assertAlmostEqual(old["regretMAE"], 1.3/9)
        self.assertAlmostEqual(new["zeroMAE"], 1.3/9)
        self.assertEqual((new["meanRegret"], new["regretMAE"]), (0, 0))
        self.assertEqual((old["correct"], old["defer"], old["wrong"]), (2, 1, 0))
        self.assertEqual((new["correct"], new["defer"], new["wrong"]), (2, 0, 1))
        self.assertEqual((new["stopped"], new["choiceCounts"], new["changed"]), (1, [1, 1, 1], 2))
        self.assertEqual((new["strictJoint"], new["strictHit"], new["gainedHits"]), (2, 2, 2))
        self.assertEqual(data["audit"]["decisions"][1]["choice"], [2, 1, 0])
        json.dumps(data, allow_nan=False)

    def test_each_episode_has_equal_weight(self):
        stats = [sample(w, [w], [[w]*3], [[0]*3], [[0]*3]) for w in range(4)]
        stats.append(pause())
        twin = sample(5, [1, 2], [[4, 1, 1], [1, 2, -1]], [[0]*3]*2, [[0]*3]*2)
        rows = merge_all(stats, twin)
        self.assertEqual(len(rows), 4)
        old, new = rows[:2]
        self.assertEqual((old["n"], old["pauseN"], old["twinN"]), (9, 3, 2))
        self.assertEqual((old["falsePause"], new["falsePause"]), (1, 0))
        self.assertEqual((old["hits"], new["hits"], new["strictJoint"]), (1, 3, 2))
        self.assertAlmostEqual(old["meanRegret"], .3/9)
        self.assertAlmostEqual(old["regretMAE"], 1.3/27)
        self.assertAlmostEqual(new["meanReward"], 2.15/9)
