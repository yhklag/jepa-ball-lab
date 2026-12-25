"""第74课。同一动作使用同一评价函数。挑战者比较同局胜负，不能用名次作为输入。"""
from contextlib import closing
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import learn
from lesson70_value import predict, take
from lesson73_value import WEIGHTS

POLICIES = ("完整旧计划", "放行即用", "上课自主", "上课全量", "同池同评", "九条同评",
            "主动首推", "前二挑战", "前四挑战", "全池挑战", "固定首推全池挑战")
ARMS = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0)
WIDTHS = (0, 0, 0, 0, 0, 0, 0, 2, 4, 9, 9)


def utility(prob):
    return (prob*prob.new_tensor(WEIGHTS)).sum(-1)


def score(model, x):
    p = predict(model["value"], x)
    # 三关共同通过是限幅和正常通过的子事件。
    p[:, :, 2] = torch.minimum(p[:, :, 2], p[:, :, :2].amin(2))
    return p, utility(p)


def rank(scores, x):
    # 完全同分时按等待帧、水平推力、垂直推力定序，避免输入槽位给强制并列者加分。
    ids = torch.arange(scores.shape[1])[None].expand_as(scores)
    for col in (15, 14, 16):
        ids = take(ids, take(x[..., col], ids).argsort(dim=1, stable=True))
    return take(ids, take(scores, ids).argsort(dim=1, descending=True, stable=True))


def duels(x, order, y=None):
    z = take(x, order)
    a, b = z[:, 1:], z[:, :1].expand_as(z[:, 1:])
    # 挑战者在前、原第一在后。胜负标签另给，同一局的压力条件完全配对。
    inputs = torch.cat([a, b[:, :, 14:], (a-b)[:, :, 14:], (a-b).abs()[:, :, 14:]], 2)
    if y is None:
        return inputs
    labels = take(y, order).bool()
    left, right = labels[:, 1:], labels[:, :1]
    target = torch.stack([left & ~right, ~left & right], -1)
    return inputs, target.flatten(2).float()


def compare(model, x, order):
    p = predict(model["challenge"], duels(x, order)).unflatten(-1, (3, 2))
    p = p/p.sum(-1, keepdim=True).clamp_min(1.)
    return p, utility(p[..., 0]-p[..., 1])


def challenge(order, net, margin):
    result = order.clone()
    advantage, pos = net.max(1)
    row = torch.where(advantage > margin)[0]
    j = pos[row]+1
    result[row, 0], result[row, j] = order[row, j], order[row, 0]
    return result


def assess(model, x, valid=None):
    values, raw = score(model, x)
    before = rank(raw, x)
    p, net = compare(model, x, before)
    orders = {k: challenge(before, net[:, :k-1], model["margin"]) for k in (2, 4, 9)}
    orders[0] = before
    if valid is not None:
        orders[1] = rank(raw.masked_fill(torch.arange(9) >= valid[:, None], -1.), x)
    return dict(values=values, raw=raw, before=before, probability=p, net=net, orders=orders)


@torch.no_grad()
def fit(examples):
    start = perf_counter()

    def block(first, last):
        items = [v for s, v in sorted(examples.items()) if first <= s//1000 <= last]
        return tuple(torch.cat([v[k] for v in items]) for k in ("x", "y"))

    x, y = block(61, 66)
    z, t = block(67, 67)
    with closing(Trainer()) as card:
        def ensemble(x, y, a, b, seed):
            result = []
            for j in range(5):
                gen = torch.Generator().manual_seed(seed+j)
                rows = torch.randint(len(x), (len(x),), generator=gen)
                result.append(learn(x[rows], y[rows], a, b, seed+j, card))
            return result

        model = dict(device=card.device, value=ensemble(x, y, z, t, 7400))

        def pairs(lo, hi):
            f, labels = block(lo, hi)
            return duels(f, rank(score(model, f)[1], f), labels)

        pair, target = pairs(68, 70)
        model["challenge"] = ensemble(pair, target, *pairs(71, 71), 7450)

    u, label = block(72, 72)
    before = rank(score(model, u)[1], u)
    _, net = compare(model, u, before)
    original = take(label, before)[:, 0]
    best = None
    for margin in [k/400 for k in range(25)]+[1.]:
        after = challenge(before, net, margin)
        won = take(label, after)[:, 0]
        totals = won.sum(0)
        key = (int((totals*totals.new_tensor([12, 5, 3])).sum()), -int((original[:, 1] > won[:, 1]).sum()),
               -int((after[:, 0] != before[:, 0]).sum()))
        if best is None or key > best:
            best = key
            model.update(margin=margin, calibration=dict(before=original.sum(0).tolist(), after=totals.tolist(),
                                                       lost=-key[1], swaps=-key[2]))
    model.update(training=dict(openings=len(x), scale=len(z), candidates=y.shape[0]*9,
                               pairs=len(pair)*8, comparisons=target.sum((0, 1)).tolist(), cal=len(u)),
                 trainSeconds=perf_counter()-start)
    return model
