"""第49课。首推只读同一开场的两个提议，在离线训练时才看后续动作树。"""
import json

import torch
from torch import nn

from experiment import RUNS
import lesson48_value as prior
from lesson49_report import evaluate, options

POLICIES = ("第45课旧策略", "第48课切换", "固定近端", "固定擦边", "长期价值", "保护选择", "低把握纠错")
WEIGHTS = RUNS / "lesson49_value.json"


@torch.no_grad()
def freeze(data, controller, swap=False):
    """按选中的首推建立初始意图，后两推用第48课冻结的网络、规则、阈值。"""
    model, settings = controller
    x = prior.visible(data)
    pred = prior.predictions(x, model)
    start = prior.initial(x)
    assert torch.equal(start, x["c0"][:, 5])  # 近端始终是第45课的首推
    branch = []
    for first in (0, 1):
        # 即使第46课当时也选近端，仍允许首推主动擦边，并以新策略接手。
        c = x["c0"].clone()
        # swap 仅用于事后对照，固定推力但交换第16帧接手的初始策略。
        c[:, 1], c[:, 5] = 1, 1-first if swap else first
        selected = prior.run(dict(x, c0=c), pred, settings)
        branch.append({k: selected[k][:, first, ..., -1] for k in ("c1", "c2")})
    return dict(c0=start, **{k: torch.stack([b[k] for b in branch], 1) for k in branch[0]})


def assemble(data, frozen, first):
    """除第45课基线外，各组给定相同前缀后必须做出相同选择。"""
    choices = dict(c0=torch.cat([data["c0"][:, :1], frozen["c0"][:, None], first], 1))
    for k in ("c1", "c2"):
        choice = frozen[k]
        tail = choice[..., None].expand(*choice.shape, first.shape[1]+1)
        choices[k] = torch.cat([data[k][..., :1], tail], -1)
    return {**data, **choices}


def outcomes(data, frozen):
    """两种首推都只接实际后续。能否留有余地单独计，不拿最佳末推冒充实得分。"""
    b = frozen["c1"]
    c = frozen["c2"].gather(2, b.unsqueeze(-1)).squeeze(-1)
    i = torch.arange(len(b))
    idx = i[:, None], torch.arange(2), b, c
    passed, hit = data["strict"][idx], data["hit"][idx]
    viable, robust = options(dict(data, c2=frozen["c2"][..., None]))
    old_b = data["c1"][:, 0, 0]
    old_c = data["c2"][i, 0, old_b, 0]
    old = data["strict"][i, 0, old_b, old_c]
    return torch.stack([passed, hit, viable >= 2, robust >= 2, old[:, None] & ~passed], -1).float()


def training_pairs(data, frozen, n):
    # 每种子只有 n 个独立开场。六种场地共享开场，只给进球率求跨场地均值。
    x = data["x0"].view(-1, 6, n, 2, 19)
    assert torch.equal(x, x[:, :1].expand_as(x))
    y = outcomes(data, frozen).view(-1, 6, n, 2, 5)
    labels = y[:, 4].clone()
    labels[..., 1] = y[..., 1].mean(1)
    return x[:, 0].flatten(0, 1), labels.flatten(0, 1)


class Opening(nn.Module):
    """读入两条首推的视觉与几何特征，联合估计各自的五项结果。"""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(32))
        self.register_buffer("scale", torch.ones(32))
        self.head = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 24),
                                  nn.SiLU(), nn.Linear(24, 10))

    @staticmethod
    def features(x):
        return torch.cat([x[:, 0], x[:, 1, :13]], 1)

    def forward(self, x):
        z = ((self.features(x)-self.mean)/self.scale).clamp(-5, 5)
        return self.head(z).reshape(-1, 2, 5)


def train(x, y, device):
    nets = nn.ModuleList()
    for seed in range(490, 495):
        torch.manual_seed(seed)
        model = Opening().to(device)
        # 按整个开场重采样，两个首推和六种环境不拆散。
        ids = torch.randint(len(x), (len(x),))
        a, b = x[ids].to(device), y[ids].to(device)
        z = model.features(a)
        model.mean.copy_(z.mean(0))
        model.scale.copy_(z.std(0).clamp_min(.04))
        opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.03)
        for _ in range(24):
            for ix in torch.randperm(len(x)).split(128):
                q, target = model(a[ix]), b[ix]
                err = q.sigmoid()-target
                loss = nn.functional.binary_cross_entropy_with_logits(q, target)
                loss += .5*(err[:, 1]-err[:, 0]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        nets.append(model.eval())
    return nets


@torch.no_grad()
def predict(nets, x):
    inputs = x.to(nets[0].mean.device)
    return torch.stack([net(inputs).sigmoid() for net in nets], 1).cpu()


def scores(pred, settings):
    passed, goal, option, repair, risk = pred.unbind(-1)
    values = passed+settings["goal"]*goal-settings["fee"]*risk
    estimates = values.mean(1)
    gap = (estimates[:, 1]-estimates[:, 0]).abs()
    spread = (values[:, :, 1]-values[:, :, 0]).std(1)
    limit = spread+settings["margin"]
    uncertain = gap <= limit
    protected = estimates+settings["option"]*option.mean(1)
    final = protected+(settings["repair"]*uncertain[:, None])*repair.mean(1)
    return dict(value=estimates, protected=protected, score=final,
                gap=gap, spread=spread, limit=limit, uncertain=uncertain)


def select(info):
    a = info["value"].argmax(1)
    return torch.stack([torch.zeros_like(a), torch.ones_like(a), a,
                        info["protected"].argmax(1), info["score"].argmax(1)], 1)


def save(nets, settings):
    weights = {k: v.tolist() for k, v in nets.state_dict().items()}
    WEIGHTS.write_text(json.dumps(dict(weights=weights, settings=settings),
                                  allow_nan=False, separators=(",", ":")), "utf8")


def load():
    doc = json.loads(WEIGHTS.read_text("utf8"))
    nets = nn.ModuleList(Opening() for _ in range(5))
    nets.load_state_dict({k: torch.tensor(v) for k, v in doc["weights"].items()})
    return nets.eval(), doc["settings"]


def calibrate(nets, data, frozen, n):
    """只在校准批上选参数。按完整开场排列，六种场地共用第0帧决策。"""
    x, y = training_pairs(data, frozen, n)
    pred = predict(nets, x)
    i = torch.arange(len(x))
    ids = torch.arange(len(data["truth"]))
    first = torch.stack([ids*0, ids*0+1], 1)
    fixed = assemble(data, frozen, first)
    routes = evaluate(fixed)[-2:]
    actual = {}
    for k in ("kind", "hit", "available"):
        actual[k] = torch.stack([r[k] for r in routes], -1).view(-1, 6, n, 2).transpose(1, 2).reshape(-1, 6, 2)
    possible = data["strict"].flatten(2).any(-1).view(-1, 6, n, 2)[:, 4].reshape(-1, 2)
    grid = []
    for goal in (.025, .05, .1, .15, .25):
        for fee in (.1, .25, .4, .55, .7, .9, 1.2):
            for option in (.05, .15, .30, .60):
                for repair in (.10, .30, .60):
                    for margin in (0., .025, .05):
                        s = dict(goal=goal, fee=fee, option=option, repair=repair, margin=margin)
                        info = scores(pred, s)
                        choice = info["score"].argmax(1)
                        hits = actual["hit"][i, :, choice].sum(0)
                        near = actual["kind"][i, 5, choice]
                        chosen = y[i, choice]
                        grid.append(dict(settings=s, strict=int(chosen[:, 0].sum()),
                                         lost=int(chosen[:, 4].sum()), robust=int(chosen[:, 3].sum()),
                                         worst=int(hits.min()), hits=int(hits.sum()), falsePause=int((near == 4).sum()),
                                         first=int(possible[i, choice].sum()),
                                         second=int(actual["available"][i, 4, choice].sum())))

    def key(r):
        return (-max(0, r["falsePause"]-.05*len(i)), -max(0, .57*len(i)-r["worst"]),
                -max(0, r["lost"]-.05*len(i)), r["strict"], r["second"], r["first"],
                r["robust"], -r["lost"], r["hits"])

    return max(grid, key=key)["settings"], grid
