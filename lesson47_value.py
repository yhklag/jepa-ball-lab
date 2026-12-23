"""同一决策前缀下的改道审查。只用当下可见的候选特征和冻结策略打分。"""
import json

import torch
from torch import nn

from experiment import RUNS
from lesson46_value import load as planner

WEIGHTS = RUNS / "lesson47_value.json"
COUNT = 5
POLICIES = ("旧策略", "直接改道", "单网审查", "五网平均", "分歧惩罚", "旧路保护")


def follow(data, stage, direct):
    """两条路线只在当前这一步干预，后续统一按第46课信用组随观察重规划。"""
    y = torch.stack([data["strict"], data["hit"]], -1).long()
    for k in range(2, stage, -1):
        c = data[f"c{k}"][..., direct]
        y = y.gather(-2, c[..., None, None].expand(*c.shape, 1, 2)).squeeze(-2)
    return y


def take(x, index):
    return x.gather(-2, index[..., None, None].expand(*index.shape, 1, x.size(-1))).squeeze(-2)


def features(x, scores):
    # 保留候选身份。数值特征一样的两条路线仍可能对应不同的物理动作。
    eye = torch.eye(x.size(-2)).expand(*x.shape[:-1], x.size(-2))
    return torch.cat([x, scores[..., 2:], eye], -1)


class PairValue(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.model = nn.Sequential(nn.Linear(2*size, 48), nn.SiLU(), nn.Linear(48, 32),
                                   nn.SiLU(), nn.Linear(32, 6))

    def forward(self, old, new):
        # 0、1、2 分别表示损失、持平和新增，严格通过与进球各有一组。
        a = ((old-self.center)/self.scale).clamp(-5, 5)
        b = ((new-self.center)/self.scale).clamp(-5, 5)
        return self.model(torch.cat([a, b], -1)).unflatten(-1, (2, 3))

    def estimate(self, old, new):
        p = self(old, new).softmax(-1)
        q = self(new, old).softmax(-1).flip(-1)
        prob = .5*(p+q)
        return torch.stack([prob[..., 0, 2], prob[..., 0, 0],
                            prob[..., 1, 2]-prob[..., 1, 0]], -1)


def train_stage(net, data, stage, indices):
    x = features(data[f"x{stage}"], data[f"v{stage}"])[indices].flatten(0, stage)
    y = follow(data, stage, 3)[indices].flatten(0, stage)
    net.center.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1)).clamp_min(.04))
    # 同一前缀的所有有序动作对都用来监督，避免只学习过去愿意改道的那些情况。
    a, b = torch.where(~torch.eye(x.size(1), dtype=torch.bool))
    labels = 1+y[:, b]-y[:, a]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.025)
    for _ in range(16):
        for idx in torch.randperm(len(x)).split(512):
            logits = net(x[idx][:, a], x[idx][:, b])
            loss = nn.functional.cross_entropy(logits.reshape(-1, 3), labels[idx].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def bootstrap(size, n, seed):
    """同一开场派生的六种场地一起抽，避免把六次重复观测当成六个独立开场。"""
    blocks = torch.arange(size).reshape(-1, 6, n).transpose(1, 2).reshape(-1, 6)
    ids = torch.randint(len(blocks), (len(blocks),), generator=torch.Generator().manual_seed(seed))
    return blocks[ids].flatten()


class Panel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(nn.ModuleList(PairValue(k) for _ in range(COUNT))
                                    for k in (23, 33, 22))
        self.register_buffer("base", torch.zeros(3))

    @torch.no_grad()
    def predict(self, stage, x, scores, old, proposal):
        z = features(x, scores)
        a, b = take(z, old), take(z, proposal)
        p = torch.stack([net.estimate(a, b) for net in self.stages[stage]], -2)
        return p*(old != proposal)[..., None, None]


def train(data, n):
    torch.manual_seed(470)
    net = Panel()
    for j in range(COUNT):
        indices = bootstrap(len(data["truth"]), n, 47000+j)
        for i in range(3):
            train_stage(net.stages[i][j], data, i, indices)
    for i in range(3):
        old, new = data[f"c{i}"][..., [0, 3]].unbind(-1)
        y = follow(data, i, 3)
        loss = take(y, old)[..., 0] > take(y, new)[..., 0]
        net.base[i] = loss[old != new].float().mean()
    return net.eval()


def estimate(p, stage, group):
    """审查按原计划的取证权重折算为通过率差，输出与终局分分开。"""
    gain, loss, hit = (p[..., 0, :] if group == 2 else p.mean(-2)).unbind(-1)
    net = p[..., 0]-p[..., 1]
    spread = net.std(-1, unbiased=False)
    score = gain-loss+.15*hit/(3., 4., 12.)[stage]
    if group >= 4:
        score = score-.5*spread
    return gain, loss, hit, spread, score


def protection(risk, hit, fee):
    """提高门槛的两种代价分别是毁掉旧证据、丢掉进球机会。"""
    return fee[0]*risk+fee[1]*(-hit).relu()


def decide(stage, old, new, p, fee):
    choices = [old, new]
    for group in range(2, 6):
        _, risk, hit, _, score = estimate(p, stage, group)
        threshold = protection(risk, hit, fee) if group == 5 else 0.
        choices.append(torch.where(score > threshold, new, old))
    return torch.stack(choices, -1)


class Reviewer:
    def __init__(self, panel, fee):
        self.direct = planner()
        self.panel = panel
        self.fee = fee

    def __call__(self, stage, x, old):
        original, scores = self.direct(stage, x, old)
        new = original[..., 3]
        p = self.panel.predict(stage, x, scores, old, new)
        return decide(stage, old, new, p, self.fee), p


def save(panel, fee):
    weights = {k: v.tolist() for k, v in panel.state_dict().items()}
    WEIGHTS.write_text(json.dumps(dict(weights=weights, fee=fee), allow_nan=False,
                                  separators=(",", ":")), "utf8")


def load():
    d = json.loads(WEIGHTS.read_text("utf8"))
    panel = Panel()
    panel.load_state_dict({k: torch.tensor(v) for k, v in d["weights"].items()})
    return Reviewer(panel.eval(), d["fee"])


def calibrate(panel, data, n):
    """只在校准集确定旧路保护的两项代价，三步共享。"""
    decisions = []
    for i in range(3):
        old, new = data[f"c{i}"][..., [0, 3]].unbind(-1)
        p = panel.predict(i, data[f"x{i}"], data[f"v{i}"], old, new)
        _, risk, hit, _, score = estimate(p, i, 5)
        decisions.append((old, new, score, risk, hit))
    rows = torch.arange(len(data["truth"]))

    def indices(c):
        a, second, last = c
        b = second[rows, a]
        return rows, a, b, last[rows, a, b]

    base = data["strict"][indices([data[f"c{i}"][..., 0] for i in range(3)])]
    grid = []
    for cost in (0., .025, .05, .10, .15, .20, .30, .50, .75, 1., 1.5, 2.):
        for goal in (0., .004, .008, .012, .016, .020, .025, .03, .04, .05, .08, .12, .18):
            fee = [cost, goal]
            idx = indices([torch.where(score > protection(risk, hit, fee), new, old)
                           for old, new, score, risk, hit in decisions])
            strict = data["strict"][idx]
            hits = data["hit"][idx].view(-1, 6, n).sum((0, 2))
            near = data["kind"][idx].view(-1, 6, n)[:, 5]
            grid.append(dict(fee=fee, strict=int(strict.sum()),
                             lost=int((base & ~strict).sum()), hits=int(hits.sum()),
                             worst=int(hits.min()), falsePause=int((near == 4).sum())))

    def key(r):
        count = len(base)//6
        # 留出少量余量。达标后才最大化严格通过数，防止靠拒绝一切新方案来过关。
        return (-max(0, r["falsePause"]-.05*count), -max(0, .58*count-r["worst"]),
                -max(0, r["lost"]-count*.07), r["strict"], r["hits"], -r["lost"])

    return max(grid, key=key), grid
