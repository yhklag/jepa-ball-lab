"""第三十五课。事后按原始观测追踪卡片来源，检查试用期和拆分都不越过八个位。"""
from functools import reduce
from operator import or_

import torch


def audit(env, log, trace=False):
    """真值仅在此处用于审计。掩码的第 k 位表示该卡包含环境 k 的观测。"""
    assert env.ndim == 2 and log["span"].shape == env.shape
    fields = ("action", "slot", "used", "source")
    for k in fields:
        assert log[k].shape == (*env.shape, 8)
    for x in (env, log["span"], *(log[k] for k in fields)):
        assert x.device.type == "cpu" and x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    assert ((env >= 0) & (env < 12)).all()
    histories = (1 << env.long()).T.tolist()
    widths = log["span"].T.tolist()
    masks = torch.empty((*env.shape, 8, 8), dtype=torch.int16) if trace else None
    groups = []
    for g in range(8):
        stats = dict(trials=0, passed=0, failed=0, merges=0, mixedMerges=0, splits=0,
                     mixedSplits=0, pureChildren=0, replaced=0, peak=0, calls=0, rejected=0, pending=0)
        limit = 8 if g < 2 else 7
        stream = torch.stack([log[k][..., g] for k in fields], -1).transpose(0, 1)
        for i, history in enumerate(histories):
            cards, frames = {}, []
            due = None
            for t, (action, slot, used, source) in enumerate(stream[i].tolist()):
                assert 0 <= action <= 7 and 0 <= slot <= 8 and 0 <= source <= 8
                if used:
                    assert used in cards and used <= limit, "只能调用读前已经存在的正式卡"
                    stats["calls"] += 1
                if due == t:
                    assert action in (1, 2, 3, 5, 7), "试用满四轮必须结算"

                if action == 4 or (g < 3 and action in (1, 2, 3)):
                    span = widths[i][t]
                    assert 1 <= span <= 9
                    width = span if g < 2 else min(span, 8)
                    assert width <= t+1
                    incoming = history[t+1-width:t+1]
                if action == 4:
                    assert g >= 3 and due is None and slot in (0, 8)
                    cards[8] = incoming
                    due = t+4
                    stats["trials"] += 1
                elif action in (5, 7):
                    if action == 5 or due is not None:
                        assert due == t
                        del cards[8]
                        due = None
                    stats["failed" if action == 5 else "rejected"] += 1
                elif action in (1, 2, 3):
                    assert 1 <= slot <= limit
                    assert (slot in cards) == (action != 1), "新建需空位，合并或替换需原卡"
                    if g >= 3:
                        assert due == t
                        # 正式写入的是试用前的候选，验证期的四轮不能掺入。
                        incoming = cards.pop(8)
                        due = None
                        stats["passed"] += 1
                    if action == 3:
                        if g < 2:
                            # 上课对照保留新旧来源的完整并集，不做拆分。
                            incoming = [reduce(or_, cards[slot]+incoming)]
                        else:
                            assert min(len(cards[slot]), len(incoming)) >= 4
                            incoming = cards[slot][-4:] + incoming[-4:]
                        stats["merges"] += 1
                        stats["mixedMerges"] += reduce(or_, incoming).bit_count() > 1
                    cards[slot] = incoming
                    stats["replaced"] += action == 2
                elif action == 6:
                    assert 1 <= source <= limit and 1 <= slot <= limit and source != slot
                    assert source in cards and len(cards[source]) == 8
                    records = cards[source]
                    stats["splits"] += 1
                    stats["mixedSplits"] += reduce(or_, records).bit_count() > 1
                    stats["replaced"] += slot in cards
                    cards[source], cards[slot] = records[:4], records[4:]
                    stats["pureChildren"] += sum(len(set(cards[j])) == 1 for j in (source, slot))
                if action:
                    assert len(cards) <= 8
                    stats["peak"] = max(stats["peak"], len(cards))
                if trace:
                    frames.append([reduce(or_, cards.get(j, ()), 0) for j in range(1, 9)])
            stats["pending"] += due is not None
            if trace:
                masks[:, i, g] = torch.tensor(frames, dtype=masks.dtype)
        groups.append(stats)
    return groups, masks
