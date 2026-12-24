"""第54课。给每条指令同时预测四种可能的结局，决策接口不接受实际故障。"""
from contextlib import closing, nullcontext

import torch

import lesson53_value as prior
from lesson52_net import Trainer
from lesson54_world import robust

POLICIES = ("完整旧计划", "第53课保护", "混合价值", "条件均值", "鲁棒决策", "随机加一", "主动生成", "保留退路")
# 加一组各自只能看到一个新候选。未参加该组的编号不能进入前三或有解分母。
BASE = tuple(range(7))
POOLS = (BASE,)*5+(BASE+(7,), BASE+(8,), BASE+(8,))


def average(z):
    return .5*z[..., 0]+z[..., 1:].mean(-1)*.5


def targets(d):
    v = torch.stack([d["strict"], d["hit"]], -1).float().transpose(1, 2)
    mixed = average(v.transpose(-1, -2))
    return torch.cat([v, mixed[:, :, None]], 2)


def estimate(model, x):
    phi = prior._features(x, model)
    raw = (phi @ x.new_tensor(model["output"])).unflatten(2, (5, 2)).clamp(0, 1)
    # 完全失效时所有指令物理等价，每局只根据原七条的均值估计这一个结果。
    raw[:, :, 2] = raw[:, :7, 2].mean(1, keepdim=True)
    return raw


def predict(model, x):
    raw = estimate(model, x)
    v = (raw*x.new_tensor(model["slope"])+x.new_tensor(model["bias"])).clamp(0, 1)
    # 候选完全相同则共享首次计算的结果，不让矩阵计算的尾差打破平局。
    first = (x[:, :, None] == x[:, None]).all(-1).long().argmax(-1)
    v = v[torch.arange(len(x))[:, None], first]
    prob, hit = v.unbind(-1)
    utility = .95*prob+.05*hit
    cond = utility[:, :, :4]
    return dict(values=prob[:, :, :4], goals=hit[:, :, :4], mixed=prob[:, :, 4],
                pooled=utility[:, :, 4], mean=average(cond), robust=robust(cond))


def guard(score, cal):
    """只在校准开场的原七条上确定保护分，不能使用新题胜负。"""
    normal = cal["strict"][:, 0, 0]
    best, choice = score.max(1)
    row = torch.arange(len(normal))
    grid = []
    for margin in (0., .01, .02, .04, .06, .08, .10, .12, .16, .20, .25, .30, .40, .60, 1.):
        use = torch.where(best > score[:, 0]+margin, choice, 0)
        passed = cal["strict"][row, :, use]
        hit = cal["hit"][row, :, use]
        lost = int((normal & ~passed[:, 0]).sum())
        reward = robust(.95*passed.float()+.05*hit.float())
        grid.append(dict(margin=margin, change=int((use != 0).sum()), lost=lost,
                         eligible=20*lost <= int(normal.sum()), score=float(reward.mean())))
    return max((g for g in grid if g["eligible"]), key=lambda g: (g["score"], -g["lost"], -g["change"]))


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    x = train["x"]
    if x.size(1) != 7 or not x.isfinite().all():
        raise ValueError("训练只接受七条原始指令的可见特征")
    projection = torch.randn(x.size(2)+1, 128, generator=torch.Generator().manual_seed(530))
    projection[:-1] /= x.size(2)**.5
    projection[-1] *= .5
    model = dict(mean=x.mean((0, 1)).tolist(), std=x.std((0, 1), unbiased=False).clamp_min(.02).tolist(),
                 projection=projection.tolist(), samples=len(x))
    with closing(Trainer()) if gpu else nullcontext() as card:
        phi = prior._features(x, model, card)
        y = targets(train).flatten(2)
        model["output"] = prior._solve(phi.flatten(0, 1), y.flatten(0, 1), card).tolist()
        model["device"] = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    # 逐输出标定，不让某一故障的胜率牵动另一故障的刻度。
    p, t = estimate(model, cal["x"]).double(), targets(cal).double()
    u = p-p.mean((0, 1))
    slope = ((u*t).sum((0, 1))/u.square().sum((0, 1)).clamp_min(1e-8)).clamp_min(0)
    model.update(slope=slope.tolist(), bias=(t.mean((0, 1))-slope*p.mean((0, 1))).tolist())
    best = guard(predict(model, cal["x"])["robust"], cal)
    return dict(**model, margin=best["margin"], protection=best)


def decide(model, previous, x):
    v = predict(model, x)
    old = prior.predict(previous, x[:, :7])["safe"]
    safe = v["robust"].clone()
    safe[:, 0] += model["margin"]
    fixed = -torch.arange(7).float().expand_as(old)
    keys = [fixed, old, v["pooled"], v["mean"], v["robust"], v["robust"], v["robust"], safe]
    scores, order = [], []
    for key, allow in zip(keys, POOLS, strict=True):
        idx = torch.tensor(allow)
        ranked = idx[key[:, idx].argsort(dim=1, descending=True, stable=True)]
        # -1 只是填充，前七个组内名次始终有效。
        order.append(torch.nn.functional.pad(ranked, (0, 8-len(idx)), value=-1))
        scores.append(torch.nn.functional.pad(key, (0, 9-key.size(1))))
    return dict(**v, scores=torch.stack(scores, 1), order=torch.stack(order, 1))
