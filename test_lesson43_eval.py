"""第 43 课。逐局检查复核标准、暂缓分母和停止探测的实际得失。"""
import json
import unittest

import torch

from lesson42 import REPORT as PREVIOUS
from lesson43_eval import summary


def cases(n):
    yes = torch.ones(n, dtype=torch.bool)
    no = ~yes
    kind = torch.full((n,), 4)
    return dict(kind=kind, truth=kind, hit=yes, used=kind-1, diff=kind, rejectsGrid=yes,
                located=yes, exists=no, exists42=no, uncertain=no, stop=no, early=no,
                error=no.float(), fixed=no)


class Lesson43Eval(unittest.TestCase):
    def test_archive_baseline(self):
        # 从旧实录逐局还原成绩。只核对旧裁判，不把旧记录当作已经做过联合搜索。
        archive = json.loads(PREVIOUS.read_text("utf8"))["stats"][4]
        records = archive["audit"][3]
        r = cases(archive["n"])
        for key in ("hit", "located", "diff", "exists"):
            r[key] = torch.tensor(records[key])
        r.update(kind=torch.tensor([k for seed in archive["bySeed"] for k in seed[3]]),
                 rejectsGrid=torch.tensor(records["strict"]), exists42=r["exists"])
        old = summary([r], 4)["rows"][0]
        self.assertEqual((old["grid"], old["strict"], old["hits"]), (209, 101, 205))

    def test_counterexamples_and_abstention(self):
        # 依次为全过、固定对照失败、未定位、仅旧搜索有解、仅新搜索有解、暂缓、答错、边界存疑。
        r = cases(8)
        for key, index in (("rejectsGrid", 1), ("located", 2), ("exists42", 3), ("exists", 4)):
            r[key] = r[key].clone()
            r[key][index] = ~r[key][index]
        r["kind"] = torch.tensor([4, 4, 4, 4, 4, -1, 1, 4])
        r["exists"][7] = True
        r["uncertain"] = torch.arange(8) == 7
        twin = dict(kind=torch.tensor([4, 1, 2, 1, 1, 1, 1, 1]), truth=torch.ones(8, dtype=torch.long))
        data = summary([r, r], 4, [twin, twin])
        old, new = data["rows"]
        self.assertEqual(data["n"], 8)
        self.assertEqual((old["strict"], new["strict42"], new["strictJoint"]), (3, 3, 1))
        self.assertEqual((new["grid"], new["strict"], new["strictHit"]), (5, 1, 1))
        self.assertEqual((new["gridOpen"], new["gridUncertain"]), (1, 1))
        self.assertEqual((new["correct"], new["wrong"], new["defer"]), (6, 1, 1))
        self.assertEqual((new["falsePause"], new["both"]), (1, 4))
        self.assertEqual((new["gained"], new["lost"]), (0, 0))

    def test_changes_are_paired_by_episode(self):
        active = dict(cases(6), rejectsGrid=torch.tensor([1, 0, 0, 1, 0, 1]).bool(),
                      hit=torch.tensor([0, 1, 0, 1, 0, 1]).bool())
        stop = dict(active, rejectsGrid=torch.tensor([0, 1, 1, 0, 0, 1]).bool(),
                    hit=torch.tensor([1, 0, 1, 0, 0, 1]).bool(), stop=torch.arange(6) < 4)
        last = summary([active, active, active, stop], 4)["rows"][3]
        self.assertEqual((last["stopped"], last["strictHit"]), (4, 2))
        self.assertEqual((last["gained"], last["lost"], last["gainedHits"], last["lostHits"]), (2, 2, 2, 2))
        self.assertEqual((last["gainedHitsLostStrict"], last["lostHitsGainedStrict"],
                          last["gainedBoth"], last["lostBoth"]), (1, 1, 1, 1))
