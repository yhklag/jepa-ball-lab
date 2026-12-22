"""第三十四课。独立检查混合来源、同轮读写顺序和八个卡位的限制。"""
import unittest

import torch

from lesson34_audit import audit


def packed(events):
    return dict(zip(("action", "slot", "used", "span"), events.unbind(-1), strict=True))


class CardAuditTest(unittest.TestCase):
    def test_merge_and_replace(self):
        env = torch.tensor([0]*9 + [1, 0, 1, 1, 0, 0, 1])[:, None]
        rows = [(0, 0, 0, 0)]*8 + [
            (1, 1, 0, 9),  # 卡 1 来自环境 0
            (3, 1, 1, 1),  # 调错后合入环境 1，纯输入也能产生混合卡
            (3, 1, 1, 1),  # 再合入环境 0，原有的污染仍在
            (2, 1, 1, 1),  # 本轮读的仍是混合卡，覆盖后只剩环境 1
            (4, 0, 1, 0),  # 拒收，卡 1 保持不变
            (1, 2, 1, 2),  # 卡 2 的输入本身就横跨两种环境
            (0, 0, 2, 0),
            (3, 1, 1, 1),  # 环境 1 再次出现，同类卡合并不算混合
        ]
        log = packed(torch.tensor(rows)[:, None, None, :])
        self.assertEqual(audit({"env": env}, log), [
            dict(writes=6, rawMixed=5, inputMixed=1, mixed=3, full=0, merged=3,
                 replaced=1, rejected=1, calls=7, cleanHits=2, mixedCalls=3,
                 wrongCalls=2, peak=2, mixedMerges=2)])

    def test_devices_and_groups_are_isolated(self):
        env = torch.zeros(10, 2, dtype=torch.long)
        events = torch.zeros(10, 2, 2, 4, dtype=torch.long)
        for i in range(8):
            events[i, :, 0] = torch.tensor([1, i+1, 0, 1])
        events[8:, :, 0] = torch.tensor([2, 8, 8, 1])
        events[8, 0, 1] = torch.tensor([1, 8, 0, 1])
        a, b = audit({"env": env}, packed(events))
        self.assertEqual((a["full"], a["peak"], a["cleanHits"]), (2, 8, 4))
        self.assertEqual((b["full"], b["peak"], b["calls"]), (0, 1, 0))

    def test_invalid_events(self):
        for row in ((1, 1, 1, 1), (1, 9, 0, 1), (0, 0, 9, 0), (2, 1, 0, 1),
                    (3, 1, 0, 1), (1, 1, 0, 0), (1, 1, 0, 2)):
            with self.subTest(row=row), self.assertRaises(AssertionError):
                audit({"env": torch.tensor([[0]])}, packed(torch.tensor(row).view(1, 1, 1, 4)))


if __name__ == "__main__":
    unittest.main()
