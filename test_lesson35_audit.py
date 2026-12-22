"""第三十五课。试用卡的时序、来源和拆分后的卡位独立核对。"""
import unittest

import torch

from lesson35_audit import audit


def empty_log(env):
    log = {k: torch.zeros(*env.shape, 8, dtype=torch.long) for k in ("action", "slot", "used", "source")}
    log["span"] = torch.full_like(env, 4)
    return log


class SourceAuditTest(unittest.TestCase):
    def test_trial_holdout_and_device_isolation(self):
        env = torch.tensor([1]*4+[11]*5+[2]*5+[4]*4)[:, None].expand(-1, 2)
        log = empty_log(env)
        log["action"][[3, 7, 8, 12, 13, 17], 0, 4] = torch.tensor([4, 1, 4, 5, 4, 7])
        log["slot"][7, 0, 4] = 1
        log["used"][8, 0, 4] = 1
        stats, masks = audit(env, log, trace=True)
        s = stats[4]
        self.assertEqual((s["trials"], s["passed"], s["failed"], s["rejected"]), (3, 1, 1, 1))
        self.assertEqual((s["peak"], s["calls"], s["pending"]), (2, 1, 0))
        self.assertEqual(masks[6, 0, 4, 7], 2)
        self.assertEqual(masks[7, 0, 4].tolist(), [2]+[0]*7)
        self.assertEqual(masks[8, 0, 4, 7], 1 << 11)
        self.assertEqual(masks[-1, 0, 4].tolist(), [2]+[0]*7)
        self.assertFalse(masks[:, 1].any())
        self.assertEqual(audit(env, log), (stats, None))

    def test_record_limit_and_legacy_union(self):
        env = torch.tensor([2]+[3]*4+[1]*4+[2]*4+[11]*4)[:, None]
        log = empty_log(env)
        log["span"][8] = 9
        for t, event in ((8, 1), (12, 3), (16, 3)):
            log["action"][t, 0, 1:3] = event
            log["slot"][t, 0, 1:3] = 1
        stats, masks = audit(env, log, trace=True)
        self.assertEqual(masks[8, 0, 1:3, 0].tolist(), [14, 10])
        self.assertEqual(masks[12, 0, 1:3, 0].tolist(), [14, 6])
        self.assertEqual(masks[16, 0, 1:3, 0].tolist(), [14+2048, 4+2048])
        self.assertEqual(stats[2]["mixedMerges"], 2)

    def test_split_and_trial_share_eight_slots(self):
        env = (torch.arange(45)//5)[:, None]
        log = empty_log(env)
        for i in range(8):
            start = 5*i+3
            log["action"][start, 0, 7] = 4
            log["action"][start+4, 0, 7] = 1 if i < 7 else 3
            log["slot"][start+4, 0, 7] = i+1 if i < 7 else 1
        log["action"][43, 0, 7] = 4
        log["action"][44, 0, 7] = 6
        log["source"][44, 0, 7] = 1
        log["slot"][44, 0, 7] = 2
        log["used"][44, 0, 7] = 1
        stats, masks = audit(env, log, trace=True)
        s = stats[7]
        self.assertEqual((s["passed"], s["pending"], s["peak"]), (8, 1, 8))
        self.assertEqual((s["mixedSplits"], s["splits"], s["pureChildren"], s["replaced"]), (1, 1, 2, 1))
        self.assertEqual(masks[43, 0, 7, 0], 129)
        self.assertEqual(masks[44, 0, 7].tolist(), [1, 128, 4, 8, 16, 32, 64, 256])

    def test_impossible_events(self):
        env = torch.zeros(8, 1, dtype=torch.long)
        for g, t, action, slot, used in ((2, 3, 1, 1, 1), (2, 3, 1, 8, 0),
                                        (4, 4, 0, 0, 8), (4, 4, 1, 1, 0),
                                        (4, 7, 0, 0, 0), (4, 7, 1, 8, 0)):
            with self.subTest(action=action, slot=slot, used=used), self.assertRaises(AssertionError):
                log = empty_log(env)
                if g == 4:
                    log["action"][3, 0, g] = 4
                log["action"][t, 0, g] = action
                log["slot"][t, 0, g] = slot
                log["used"][t, 0, g] = used
                audit(env, log)


if __name__ == "__main__":
    unittest.main()
