"""学习候选动作价值、取证机会和同局后悔。模型的输入没有真实类别或事后得分。"""
import json

import torch
from torch import nn

from lesson44 import WEIGHTS

# 0.85 严格通过 + 0.15 进球。两条路线之间可能出现的非负分差。
LOSSES = torch.tensor([0., .15, .70, .85, 1.])


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('price', torch.tensor(.85))
        # 所有路线共享参数。其余路线通过极值汇总，顺序和名称不作为特征。
        self.local = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 2))
        self.chance = nn.Sequential(nn.Linear(25, 24), nn.SiLU(), nn.Linear(24, 1))
        self.regret = nn.Sequential(nn.Linear(33, 32), nn.SiLU(), nn.Linear(32, 24),
                                    nn.SiLU(), nn.Linear(24, len(LOSSES)))

    def forward(self, x):
        r = x["routes"]
        context = torch.cat([x["context"], r.amax(1), r.amin(1)], 1)
        joint = torch.cat([r, context[:, None].expand(-1, r.size(1), -1)], -1)
        return self.local(r), self.chance(context), self.regret(joint)


def fit(x, y):
    """标签仅来自训练开场的三次复放。机会表示三路中至少一路严格通过。"""
    torch.manual_seed(440)
    net = Value()
    opt = torch.optim.AdamW(net.parameters(), lr=.008, weight_decay=.005)
    possible = y["strict"].any(1)
    classes = (y["regret"][..., None]-LOSSES).abs().argmin(-1)
    binary = nn.BCEWithLogitsLoss()
    for _ in range(45):
        for ix in torch.randperm(len(possible)).split(384):
            value, chance, regrets = net({k: x[k][ix] for k in ("routes", "context")})
            mask = possible[ix]
            loss = binary(value[..., 1], y["hit"][ix].float())+binary(chance[:, 0], mask.float())
            if mask.any():
                loss += binary(value[mask, :, 0], y["strict"][ix][mask].float())
            loss += nn.functional.cross_entropy(regrets.flatten(0, 1), classes[ix].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def save(net):
    weights = {k: v.tolist() for k, v in net.state_dict().items()}
    WEIGHTS.write_text(json.dumps(weights, allow_nan=False, separators=(",", ":")), "utf8")


def load():
    net = Value()
    net.load_state_dict({k: torch.tensor(v) for k, v in json.loads(WEIGHTS.read_text("utf8")).items()})
    return net.eval()


@torch.no_grad()
def decide(net, x):
    logits, opportunity, losses = net(x)
    evidence, hit = logits.sigmoid().unbind(2)
    chance = opportunity.sigmoid()
    p = losses.softmax(-1)
    mean = (p*LOSSES).sum(-1)
    serious = p[..., 2:].sum(-1)  # 错失严格通过，即使进球也至少损失 .70
    r = x["routes"]
    old = .9*r[..., 2]+.1*r[..., 4]+.20*r[..., 3]
    fixed = .85*evidence+.15*hit
    weight = net.price*chance/(net.price*chance+.15)
    adaptive = weight*evidence+(1-weight)*hit
    # 将直接估计的取证价值差与错失证据的风险差等权组合，进球项不变。
    corrected = .5*net.price*(chance*evidence-serious)+.15*hit
    weight = weight[:, 0]
    decisions = []
    for i, score in enumerate((old, fixed, adaptive, corrected)):
        # 相同特征可能因批内位置出现末位浮点差，百万分之一内按候选先后打破平局。
        tied = score >= score.amax(1, keepdim=True)-1e-6
        choice = x["baseline"] if i == 0 else tied.long().argmax(1)
        # 前三组用价值差估计后悔，末组单独学习反事实分差的分布。
        estimate = mean if i == 3 else (score.amax(1, keepdim=True)-score).clamp(0, 1)
        decisions.append(dict(choice=choice, regret=estimate, weight=weight if i >= 2 else
                              torch.full_like(weight, .85 if i else 1/1.2),
                              evidence=evidence if i else .9*r[..., 2]+.1*r[..., 4],
                              hit=hit if i else r[..., 3]))
    return decisions


@torch.no_grad()
def calibrate(net, x, y, n):
    """仅用独立校准集选两组共用的取证系数。每个种子按六类环境、每类 n 局复原。"""
    grid = []
    for price in [.85]+[i*.5 for i in range(2, 21)]:
        net.price.fill_(price)
        scores = []
        for d in decide(net, x)[2:]:
            idx = torch.arange(len(d["choice"])), d["choice"]
            hits = y["hit"][idx].unflatten(0, (-1, 6, n)).float().mean((0, 2))
            strict = y["strict"][idx].sum().item()/(len(d["choice"])//6)
            scores.append(dict(worst=float(hits.min()), strict=strict))
        grid.append(dict(price=price, scores=scores))
    # 各环境进球率留 4 个百分点余量，在此基础上优先提高两组中较低的严格通过率。
    def rank(row):
        worst = min(s["worst"] for s in row["scores"])
        return min(.54, worst), min(s["strict"] for s in row["scores"]), worst
    net.price.fill_(max(grid, key=rank)["price"])
    return grid
