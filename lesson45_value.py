"""从第二推的完整后续学价值。标签来自离线回放，推理只看第16帧。"""
import json
import math

import torch
from torch import nn

from lesson45 import WEIGHTS

COST = 6.


class Horizon(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(15, 24), nn.SiLU())
        self.value = nn.Sequential(nn.Linear(24+13, 32), nn.SiLU(), nn.Linear(32, 4))
        # 对照头和高代价头使用相同的结构和初值。重大损失分为第二推选错与末推漏选。
        self.risk = nn.Sequential(nn.Linear(15*2+13, 32), nn.SiLU(), nn.Linear(32, 2))
        self.weighted = nn.Sequential(nn.Linear(15*2+13, 32), nn.SiLU(), nn.Linear(32, 2))
        self.weighted.load_state_dict(self.risk.state_dict())
        self.register_buffer("price", torch.tensor(1.))
        self.register_buffer("margin", torch.tensor(0.))

    def forward(self, x):
        r = x["routes"]
        context = x["context"][:, None].expand(-1, 3, -1)
        values = self.value(torch.cat([self.local(r), context], -1))
        joint = torch.cat([r, r.amax(1, keepdim=True)-r, context], -1)
        return values, self.risk(joint), self.weighted(joint)


def fit(x, y):
    torch.manual_seed(450)
    net = Horizon()
    targets = torch.stack([y["strict"], y["hit"], y["available"], y["count"]/3], -1)
    fail = torch.stack([y["regret"] >= .70, y["lateRegret"] >= .70], -1).float()
    opt = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.02)
    binary = nn.BCEWithLogitsLoss()
    costly = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(COST))
    for _ in range(36):
        for idx in torch.randperm(len(targets)).split(256):
            value, risk, weighted = net({k: v[idx] for k, v in x.items()})
            loss = binary(value, targets[idx])+binary(risk, fail[idx])+costly(weighted, fail[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def save(net):
    weights = {k: v.tolist() for k, v in net.state_dict().items()}
    WEIGHTS.write_text(json.dumps(weights, allow_nan=False, separators=(",", ":")), "utf8")


def load():
    net = Horizon()
    weights = json.loads(WEIGHTS.read_text("utf8"))
    net.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    return net.eval()


def winner(score):
    tied = score >= score.amax(1, keepdim=True)-1e-6
    return tied.long().argmax(1)


@torch.no_grad()
def decide(net, x):
    value, risk, weighted = net(x)
    e, hit, options, breadth = value.sigmoid().unbind(-1)
    ordinary = risk.sigmoid()
    # 正例加权使最优赔率放大 COST 倍，在概率空间使用前先换回原先的赔率尺度。
    corrected = (weighted-math.log(COST)).sigmoid()
    future = .5*e+.25*options+.25*breadth
    def score(proof):
        # 学习组用相同门槛。相对旧动作的预计收益差太小时保留旧路线。
        keep = torch.zeros_like(proof)
        keep[:, 0] = net.margin
        return net.price*(proof+keep)+.15*hit
    def protect(p):
        bad, late = p.unbind(-1)
        return score((future-.5*bad-.25*late)/1.5)
    # 最后一项只在报告中作对照，风险决策相同，但风险头未加权。
    values = [None, score(e), score(future), protect(corrected), protect(ordinary)]
    return [dict(choice=torch.zeros(len(e), dtype=torch.long) if s is None else winner(s),
                 evidence=e, hit=hit, options=options, risk=(corrected if i == 3 else ordinary)[..., 0])
            for i, s in enumerate(values)]


@torch.no_grad()
def calibrate(net, x, y, n):
    """固定校准集。各学习组共用价格和改道门槛，避免单独给末组挑参。"""
    grid = []
    ids = torch.arange(len(x["routes"]))
    for price in (.85, 1.5, 2., 3., 4., 6., 8., 12.):
        for margin in (0., .01, .02, .03, .04):
            net.price.fill_(price)
            net.margin.fill_(margin)
            scores = []
            for d in decide(net, x)[1:4]:
                idx = ids, d["choice"]
                hits = y["hit"][idx].unflatten(0, (-1, 6, n)).float().mean((0, 2))
                scores.append(dict(strict=int(y["strict"][idx].sum()), worst=float(hits.min()),
                                   hits=int(y["hit"][idx].sum())))
            grid.append(dict(price=price, margin=margin, scores=scores))

    def rank(row):
        s = row["scores"]
        return (min(.57, min(g["worst"] for g in s)), min(g["strict"] for g in s),
                sum(g["strict"] for g in s), sum(g["hits"] for g in s))

    best = max(grid, key=rank)
    net.price.fill_(best["price"])
    net.margin.fill_(best["margin"])
    return grid
