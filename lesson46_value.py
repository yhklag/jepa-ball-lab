"""反向训练每个决策时点。兑现的分数来自后继策略，绝不按真实结局取最大值。"""
import json

import torch
from torch import nn

from lesson46 import WEIGHTS


def best(score):
    return (score >= score.amax(-1, keepdim=True)-1e-6).long().argmax(-1)


def siblings(v):
    """对每个选项分别减去其他可选动作的均值。最后一维为各项收益。"""
    return (v*v.size(-2)-v.sum(-2, keepdim=True))/(v.size(-2)-1)


class Stage(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(size, 32), nn.SiLU())
        self.value = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2))
        self.credit = nn.Sequential(nn.Linear(2*size, 32), nn.SiLU(), nn.Linear(32, 24),
                                    nn.SiLU(), nn.Linear(24, 2))

    def forward(self, x):
        h = self.embed(x)
        return self.value(h), self.credit(torch.cat([x, siblings(x)], -1))


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(Stage(k) for k in (19, 28, 17))
        self.register_buffer("price", torch.full((3,), 6.))
        self.register_buffer("margin", torch.zeros(3))

    def rank(self, stage, x, old, value, credit):
        q = value.sigmoid()
        def weigh(v):
            return self.price[stage]*(v[..., 0]+self.margin[stage]*previous)+.15*v[..., 1]
        previous = nn.functional.one_hot(old, x.size(-2)).float()
        probe = x[..., 0] if stage == 0 else previous
        return torch.stack([previous, probe, weigh(q),
                            weigh(.5*siblings(q)+.5*credit)], -1)

    @torch.no_grad()
    def forward(self, stage, x, old):
        v = self.rank(stage, x, old, *self.stages[stage](x))
        return best(v.transpose(-1, -2)), v


def save(net):
    WEIGHTS.write_text(json.dumps({k: v.tolist() for k, v in net.state_dict().items()},
                                  separators=(",", ":"), allow_nan=False), "utf8")


def load():
    net = Controller()
    net.load_state_dict({k: torch.tensor(v) for k, v in json.loads(WEIGHTS.read_text("utf8")).items()})
    return net.eval()


def next_return(values, choice):
    """选定每个前缀下的下一步，回传实际执行结果。"""
    return values.gather(-2, choice[..., None, None].expand(*choice.shape, 1, 2)).squeeze(-2)


def fit_stage(net, stage, x, returns, paired):
    layer = net.stages[stage]
    opt = torch.optim.AdamW(layer.parameters(), lr=.006, weight_decay=.02)
    x = x.flatten(0, stage)
    target = returns.flatten(0, stage)
    contrast = siblings(paired.flatten(0, stage))
    for _ in range(30):
        for idx in torch.randperm(len(x)).split(384):
            predict, credit = layer(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(predict, target[idx])
            loss += nn.functional.mse_loss(credit, contrast[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def returns(data):
    return torch.stack([data["strict"], data["hit"]], -1).float()


def stage_merits(scores, direct, paired, n):
    """在该阶段所有可达前缀上平均，不按真实结果选前缀。"""
    points = []
    for choice, labels in zip(scores.unbind(-1)[2:], (direct, paired), strict=True):
        picked = next_return(labels, best(choice))
        passed, hit = picked.reshape(len(picked), -1, 2).mean(1).unbind(1)
        by_world = hit.reshape(-1, 6, n).mean((0, 2))
        points.append(dict(strict=float(passed.sum()*6/len(hit)), worst=float(by_world.min()),
                           hit=float(hit.mean()), changed=float((best(choice) != scores[..., 0].argmax(-1)).float().mean())))
    return points


@torch.no_grad()
def calibrate(net, stage, data, direct, paired, n):
    x = data[f"x{stage}"]
    old = data[f"b{stage}"] if stage else torch.zeros_like(data["truth"])
    grid = []
    logits, credit = net.stages[stage](x)
    for price in (.85, 1.5, 2., 2.5, 3., 4., 5., 6., 8., 12., 18.):
        for margin in (0., .01, .025):
            net.price[stage] = price
            net.margin[stage] = margin
            scores = net.rank(stage, x, old, logits, credit)
            metrics = stage_merits(scores, direct, paired, n)
            grid.append(dict(price=price, margin=margin, metrics=metrics))

    def key(row):
        a, b = row["metrics"]
        return (min(.58, a["worst"], b["worst"]), min(a["strict"], b["strict"]),
                a["strict"]+b["strict"], a["hit"]+b["hit"])

    winner = max(grid, key=key)
    net.price[stage] = winner["price"]
    net.margin[stage] = winner["margin"]
    return winner


def fit(data, validation, n):
    torch.manual_seed(460)
    net = Controller()
    direct = paired = returns(data)
    val_direct = val_paired = returns(validation)
    settings = []
    for stage in (2, 1, 0):
        x = data[f"x{stage}"]
        fit_stage(net, stage, x, direct, paired)
        settings.insert(0, calibrate(net, stage, validation, val_direct, val_paired, n))
        if stage:
            choices, _ = net(stage, x, data[f"b{stage}"])
            direct = next_return(direct, choices[..., 2])
            paired = next_return(paired, choices[..., 3])
            check, _ = net(stage, validation[f"x{stage}"], validation[f"b{stage}"])
            val_direct = next_return(val_direct, check[..., 2])
            val_paired = next_return(val_paired, check[..., 3])
    return net.eval(), settings
