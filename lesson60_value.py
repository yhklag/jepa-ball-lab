"""第60课。先保留互补动作，再分条件比较。真实结果只用于训练和事后判卷。"""
from contextlib import closing, nullcontext

import torch

import lesson59_value as last
from lesson52_net import Trainer
from lesson53_value import _features, _solve
from lesson55_value import estimate, learn

POLICIES = ("完整旧计划", "放行即用", "第59课在线", "单备选", "顺排五条", "互补两条",
            "互补三条", "总分排序", "分条件排序", "头部加权", "门槛保护")


def labels(normal, proof, cap):
    return torch.stack([normal, proof, cap, normal & proof & cap], 2)


def targets(data):
    normal, cap = data["strict"][:, :2].unbind(1)
    return labels(normal, data["proof"], cap)


def solve_pairs(phi, y, valid, card, head=None):
    """同局一胜一负才提供顺序。仅双方都进前三时，重复该对至四份。"""
    weights = []
    for outcome in y.unbind(2):
        n, a, b = last.comparisons(outcome.float(), valid)
        diff = phi[n, a]-phi[n, b]
        if head is not None:
            hard = diff[head[n, a] & head[n, b]]
            diff = torch.cat([diff, hard.repeat(3, 1)])
        weights.append(_solve(diff, diff.new_ones(len(diff), 1), card))
    return torch.cat(weights, 1)


def first_three(score, valid):
    order = score.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    return torch.zeros_like(valid).scatter_(1, order[:, :3], True) & valid


def cross_fit(phi, y, valid, ids, card):
    # 按原始开场分半。即使自助抽样重复，同一局也不会给自己的前三名提供胜负标签。
    side = ids < len(ids)//2
    head = torch.zeros_like(valid)
    for test in (side, ~side):
        weights = solve_pairs(phi[~test], y[~test], valid[~test], card)
        head[test] = first_three((phi[test] @ weights).mean(2), valid[test])
    return head


def shortlist(indices, k):
    keep = torch.zeros(len(indices), 9, dtype=torch.bool)
    keep[:, 0] = True
    return keep.scatter_(1, indices[:, :k], True)


def complement(values, rank, valid):
    """先固定上课首个提议。按网络和条件分别保留当前最高预测，再算加入一条的边际增益。"""
    n = torch.arange(len(rank))
    eligible = valid.clone()
    eligible[:, 0] = False
    plain = rank.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :5]
    covered = values[:, 0]
    chosen, gains = [], []
    for i in range(5):
        increase = (values-covered[:, None]).clamp_min(0).mean((2, 3))
        # 增益相同时优先总分排序高的候选，再以编号打破平局。
        best = increase.masked_fill(~eligible, -torch.inf).amax(1, keepdim=True)
        j = plain[:, 0] if i == 0 else rank.masked_fill(~eligible | (increase != best), -torch.inf).argmax(1)
        covered = torch.maximum(covered, values[n, j])
        eligible[n, j] = False
        chosen.append(j)
        gains.append(increase[n, j])
    return plain, torch.stack(chosen, 1), torch.stack(gains, 1)


def predict(models, x, rank, valid):
    forecasts = torch.stack([estimate(h, x) for h in models], 2)
    plain, diverse, gains = complement(forecasts, rank, valid)
    scores = []
    for h in models:
        scores.append(_features(x, h) @ x.new_tensor(h["weights"]))
    conditional, focused = torch.stack(scores).mean(0).split(4, 2)
    average = focused.mean(2)
    top = average.masked_fill(~shortlist(diverse, 5), -torch.inf).argmax(1)
    advantage = average[torch.arange(len(top)), top]-average[:, 0]
    return dict(estimates=forecasts.mean(2), conditional=conditional, focused=focused, top=top,
                advantage=advantage, plain=plain, diverse=diverse, gains=gains)


@torch.no_grad()
def fit(train, cal, previous, *, gpu=True):
    x, _, valid = last.tasks(train)
    z, utility, mask = last.tasks(cal)
    y, check = targets(train), targets(cal)
    models = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        # 与上课总分排序沿用同样的整局抽样、投影和输入，单独拟合四个条件。
        for seed in range(590, 595):
            ids = torch.randint(len(x), (len(x),), generator=torch.Generator().manual_seed(10000+seed))
            a, b, ok = x[ids], y[ids], valid[ids]
            h = learn(a[ok][:, None], b[ok][:, None].float(), z[mask][:, None],
                      check[mask][:, None].float(), seed, card)
            phi = _features(a, h, card)
            head = cross_fit(phi, b, ok, ids, card)
            basic = solve_pairs(phi, b, ok, card)
            focused = solve_pairs(phi, b, ok, card, head)
            h["weights"] = torch.cat([basic, focused], 1).tolist()
            models.append(h)
        device = card.device.split(" · ")[0]+" · OpenCL 隐层和训练矩阵，CPU 解输出层" if card else "CPU"
    ref = last.predictions(previous["models"], z, cal["allowed"])
    pred = predict(models, z, ref["rank"], mask)
    gate = last.calibrate(dict(lower=pred["advantage"], proposal=pred["top"]), cal, utility)
    return dict(models=models, device=device, samples=len(x), margin=gate["margin"], calibration=gate)


def decide(model, visible, ref):
    """只用第16帧可见输入、上课冻结分数与同一批假想复核。名单外候选不可用于决策。"""
    valid = torch.arange(9) < (8+(ref["state"] == 2))[:, None]
    rank = ref["rank"]
    info = predict(model["models"], last.features(visible["x"], ref), rank, valid)
    plain, diverse = info["plain"], info["diverse"]
    fixed = shortlist(diverse, 0)
    five = shortlist(diverse, 5)
    menus = torch.stack([fixed, valid, valid, shortlist(diverse, 1), shortlist(plain, 5),
                         shortlist(diverse, 2), shortlist(diverse, 3), five, five, five, five], 1)
    conditional = info["conditional"].mean(2)
    focused = info["focused"].mean(2)
    guard = focused.clone()
    hold = info["advantage"] <= model["margin"]
    guard[hold, 0] = guard[hold].masked_fill(~five[hold], -torch.inf).amax(1)
    scores = torch.stack([*ref["scores"][:, [0, 1, 10]].unbind(1), conditional, conditional, conditional,
                          conditional, rank, conditional, focused, guard], 1)
    # 减去跨度保证完整排序中名单内在前。前3组的对照顺序保留上课定义。
    selected = scores[:, 3:]
    span = selected.amax(2, keepdim=True)-selected.amin(2, keepdim=True)+1
    selected.sub_((~menus[:, 3:])*span)
    counts = valid.sum(1, keepdim=True).expand(-1, len(POLICIES)).clone()
    counts[:, 0] = 8
    scores.masked_fill_(torch.arange(9) >= counts[:, :, None], -100.)
    order = scores.argsort(dim=2, descending=True, stable=True)
    kept = {k: ref[k] for k in ("pool", "state", "flat", "stages", "anchor", "test", "same", "normal",
                                "ratios", "caps", "opponent", "rank", "proposal")}
    return dict(**kept, **info, shortlist=menus, scores=scores, counts=counts, order=order, choice=order[:, :, 0])
