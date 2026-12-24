"""第55课。以同一开场下配对的执行结果为监督，真实故障不进入推理接口。"""
from contextlib import closing, nullcontext

import torch

import lesson53_value as net
import lesson54_value as previous
from lesson52_net import Trainer
from lesson55_world import IDS

POLICIES = ("完整旧计划", "第54课主动", "第54课保护", "共同概率", "净收益审查", "固定压力", "主动证伪", "有限保护")


def labels(strict):
    normal, cap, dead, turn = strict.bool().unbind(1)
    joint = normal & cap
    triple = joint & turn
    all_four = triple & dead
    gain = joint & ~joint[:, :1]
    loss = ~joint & joint[:, :1]
    return (torch.stack([joint, triple, all_four, normal, cap], -1).float(),
            torch.stack([gain, loss], -1).float())


def paired(x):
    # 直接比较相同观察下当前动作与旧动作，保留差异的方向与幅度。
    delta = x[:, :, 16:]-x[:, :1, 16:]
    return torch.cat([x, delta, delta.abs()], -1)


def estimate(head, x):
    h = net._features(x, head)
    y = (h @ x.new_tensor(head["output"])).clamp(0, 1)
    return (y*x.new_tensor(head["scale"])+x.new_tensor(head["offset"])).clamp(0, 1)


def learn(train, target, cal, check, seed, card):
    d = train.size(-1)
    projection = torch.randn(d+1, 192, generator=torch.Generator().manual_seed(seed))
    projection[:-1] /= d**.5
    projection[-1] *= .5
    head = dict(mean=train.mean((0, 1)).tolist(), std=train.std((0, 1), unbiased=False).clamp_min(.02).tolist(),
                projection=projection.tolist(), scale=1., offset=0.)
    features = net._features(train, head, card).flatten(0, 1)
    head["output"] = net._solve(features, target.flatten(0, 1), card).tolist()
    a = estimate(head, cal).double()
    u = a-a.mean((0, 1))
    slope = ((u*check).sum((0, 1))/u.square().sum((0, 1)).clamp_min(1e-8)).clamp_min(0)
    head.update(scale=slope.tolist(), offset=(check.double().mean((0, 1))-slope*a.mean((0, 1))).tolist())
    return head


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    for data in (train, cal):
        x, y = data["x"], data["strict"]
        if x.ndim != 3 or x.size(1) != 8 or not len(x) or y.shape != (len(x), 4, 8) or not x.isfinite().all():
            raise ValueError("需要同一开场的八条候选和四种执行结果")
    direct, pair = labels(train["strict"])
    y, z = labels(cal["strict"])
    with closing(Trainer()) if gpu else nullcontext() as card:
        joint = learn(train["x"], direct, cal["x"], y, 550, card)
        # 与自身比较必然无得失，不能让大量恒零标签影响改道概率。
        change = learn(paired(train["x"])[:, 1:], pair[:, 1:], paired(cal["x"])[:, 1:], z[:, 1:], 551, card)
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    return dict(direct=joint, change=change, device=device, samples=len(direct), margin=0.)


def predict(model, x):
    joint, three, four, normal, cap = estimate(model["direct"], x).unbind(-1)
    gain, loss = estimate(model["change"], paired(x)).unbind(-1)
    same = (x == x[:, :1]).all(-1)
    gain = gain.masked_fill(same, 0.)
    loss = loss.masked_fill(same, 0.)
    three = torch.minimum(three, joint)
    return dict(joint=joint, triple=three, allFour=torch.minimum(three, four),
                minimum=torch.minimum(normal, cap), product=normal*cap,
                gain=gain, loss=loss, net=gain-loss)


def decide(model, old, x, stress):
    info = previous.predict(old, x)
    r = info["robust"]
    safe = r.clone()
    safe[:, 0] += old["margin"]
    q = predict(model, x)
    joint = .45*r+.55*q["joint"]
    change = .45*r+.55*(q["joint"]+q["joint"][:, :1]+q["net"])*.5
    fixed = change+stress[:, 0, :, 3]
    active = change+stress[:, 1, :, 3]
    guarded = active.clone()
    guarded[:, 0] += model["margin"]
    baseline = -torch.arange(len(IDS)).float().expand_as(r)
    scores = torch.stack([baseline, r, safe, joint, change, fixed, active, guarded], 1)
    order = scores.argsort(dim=2, descending=True, stable=True)
    return dict(order=order, choice=order[:, :, 0], scores=scores, stress=stress,
                values=info["values"], goals=info["goals"], **q)


def protect(data, active):
    # 只看校准题。旧胜局损失不超过5%时，优先兼顾、再看限幅与正常。
    y = data["strict"]
    normal = y[:, 0, 0]
    row = torch.arange(len(y))
    best, j = active.max(1)
    grid = []
    for margin in (0., .01, .02, .04, .06, .08, .10, .12, .16, .20, .25, .3, .4, .6, 1., 2.):
        use = torch.where(best > active[:, 0]+margin, j, 0)
        a, b = y[row, :2, use].unbind(1)
        lost = int((normal & ~a).sum())
        grid.append(dict(margin=margin, change=int((use != 0).sum()), lost=lost,
                         eligible=20*lost <= int(normal.sum()), score=int(2*(a & b).sum()+a.sum()+b.sum())))
    return max((g for g in grid if g["eligible"]), key=lambda d: (d["score"], -d["lost"], -d["change"]))
