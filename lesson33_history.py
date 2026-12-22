"""第三十三课。重放上课的付费校准串，分别核对初遇和重逢时的正负迁移。"""
import json

import torch

from lesson3 import generator
from lesson31_eval import mean
from lesson32 import REPORT, masks
from lesson32_world import calibrate, schedule
from lesson33_memory import trust


def compare(hit, weight, mask):
    """按周期算命中率，按装置聚类估计配对差的标准误。每台入选的周期数可以不同。"""
    sizes = mask.sum(0)
    n = int(sizes.sum())

    def pair(new, base):
        gain = (mask & new & ~base).sum(0)
        loss = (mask & ~new & base).sum(0)
        diff = gain - loss
        delta = int(diff.sum()) / n
        residual = diff - delta*sizes.double()
        se = float(residual.std()) * len(sizes)**.5 / n
        return dict(helped=int(gain.sum()), hurt=int(loss.sum()),
                    delta=round(delta, 7), se=round(se, 7))

    cold, warm, gate, equal = hit.unbind(2)
    hits = hit[mask].sum(0).tolist()
    return dict(n=n, hits=hits, rates=[round(k/n, 7) for k in hits], weight=mean(weight[mask]),
                warmCold=pair(warm, cold), gateWarm=pair(gate, warm), gateCold=pair(gate, cold),
                gateEqual=pair(gate, equal), equalWarm=pair(equal, warm))


def report(actual, hit, weight):
    # 仅事后读取真值。沿用上课口径，跳过开机和末尾不足四周期的片段。
    _, returning, age = masks(actual)
    start = torch.arange(len(actual))[:, None] - age
    early = (age < 4) & (start > 0) & (start + 4 <= len(actual))
    return dict(n=actual.size(1), fresh=compare(hit, weight, early & ~returning),
                old=compare(hit, weight, early & returning))


@torch.no_grad()
def summarize(device):
    previous = json.loads(REPORT.read_text("utf8"))
    parts, runs = [], []
    for source in previous["runs"]:
        seed = source["seed"]
        actual, _ = schedule(source["n"], seed)
        bits, _ = calibrate(actual.to(device), generator(32100000 + seed))
        memory = trust(bits, source["cal"])
        post = memory["cold"]["post"], memory["warm"]["post"], memory["post"], memory["equal"]
        pred = torch.stack([p.argmax(-1) for p in post], -1)
        data = actual, pred.cpu() == actual[..., None], memory["weight"].cpu()
        run = report(*data)
        for name in ("fresh", "old"):
            if (run[name]["n"] != source["reuse"][name+"N"] or
                    run[name]["rates"][:2] != [s[name] for s in source["scores"][3:5]]):
                raise ValueError(f"第 32 课种子 {seed} 的 {name} 识别率未复现")
        parts.append(data)
        runs.append(dict(seed=seed, **run))
    pooled = report(*(torch.cat(columns, 1) for columns in zip(*parts)))
    return dict(methods=("无经验库", "旧库复用", "信任门控", "等权折中"), rounds=previous["rounds"],
                runs=runs, **pooled)
