"""第三十四课。决策结束后用真实环境编号追踪每个卡位的来源，不把标签交给模型。"""
import torch

from lesson33_memory import CAPACITY, WINDOW


def audit(tape, log):
    """事件按 [周期, 装置, 组] 记录。每组独立核对先调用、后写入的卡片历史。"""
    env = tape["env"]
    events = torch.stack([log[k] for k in ("action", "slot", "used", "span")], dim=-1)
    assert env.ndim == 2 and events.ndim == 4 and events.shape[:2] == env.shape
    assert env.device.type == events.device.type == "cpu"
    histories = env.T.tolist()
    groups = []
    for stream in events.unbind(2):
        stats = dict(writes=0, rawMixed=0, inputMixed=0, mixed=0, full=0, merged=0,
                     replaced=0, rejected=0, calls=0, cleanHits=0, mixedCalls=0,
                     wrongCalls=0, peak=0, mixedMerges=0)
        for history, rows in zip(histories, stream.transpose(0, 1).tolist(), strict=True):
            cards = {}
            for t, (action, slot, used, span) in enumerate(rows):
                assert 0 <= slot <= CAPACITY and 0 <= used <= CAPACITY
                # 同轮覆盖或合并不能改变读前调用的来源，也不能提前调用刚建的新卡。
                if used:
                    assert used in cards, "调用了空卡位"
                    sources = cards[used]
                    stats["calls"] += 1
                    if len(sources) > 1:
                        stats["mixedCalls"] += 1
                    elif history[t] in sources:
                        stats["cleanHits"] += 1
                    else:
                        stats["wrongCalls"] += 1
                if action in (0, 4):
                    stats["rejected"] += action == 4
                    continue
                assert action in (1, 2, 3) and slot > 0
                assert (slot in cards) == (action != 1), "新建需空位，替换和合并需已有卡"
                assert 1 <= span <= min(t+1, WINDOW)
                raw = set(history[max(0, t+1-WINDOW):t+1])
                incoming = set(history[t+1-span:t+1])
                stats["writes"] += 1
                stats["rawMixed"] += len(raw) > 1
                stats["inputMixed"] += len(incoming) > 1
                if action == 3:
                    cards[slot].update(incoming)
                    stats["merged"] += 1
                    stats["mixedMerges"] += len(cards[slot]) > 1
                else:
                    cards[slot] = incoming
                    stats["replaced"] += action == 2
                stats["mixed"] += len(cards[slot]) > 1
            # 替换与合并始终占原位，因此末轮占用也是这台装置的峰值。
            stats["peak"] = max(stats["peak"], len(cards))
            stats["full"] += len(cards) == CAPACITY
        groups.append(stats)
    return groups
