"""第64课。学习同场限幅下的胜负差，先形成提议，再用独立数据校准排序置信度。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
from lesson61_value import draw, pressure, select3

POLICIES = ("完整旧计划", "放行即用", "上课搜索", "上课重排", "上课保护", "常规样本",
            "关键样本", "重复标签", "重复预演", "等量随机", "置信放行")


def menu(ref):
    top = ref["order"][:, 8, :5]
    return torch.cat([torch.zeros_like(top[:, :1]), top], 1)


def paired(visible, ref, routes, stress, ratios):
    """[开场, 5条挑战路线, 轮次, 特征]。只有预演能进入接口。"""
    x = torch.cat([visible["x"], ref["normal"][..., None], ref["same"][..., None],
                   ref["caps"], ref["conditional"], ref["rank"][..., None]], 2)
    x = select3(x, routes)
    gap = x[:, 1:, 16:]-x[:, :1, 16:]
    base = torch.cat([x[:, 1:], gap], 2)
    before, after = stress[:, :1], stress[:, 1:]
    ratio = ratios[:, None].expand_as(after)
    command = x[:, 1:, 16:18, None]*ratio[:, :, None]
    signals = torch.stack([ratio, before.expand_as(after), after, after-before,
                           command[:, :, 0], command[:, :, 1]], 3)
    return torch.cat([base[:, :, None].expand(-1, -1, len(ratios[0]), -1), signals], 3)


def targets(results):
    """同一比例下胜者相对0号的收益。双赢、双输的收益均为零。"""
    return results[:, 1:].float()-results[:, :1].float()


def sample(data, rows, rounds, boost):
    x = data["x"][rows, :, :rounds]
    delta = targets(data["real"][rows, :, :rounds])
    valid = (data["routes"][rows, 1:] != 0)[:, :, None].expand_as(delta)
    x, y = x[valid], delta[valid]
    if boost:
        flip = (y != 0).nonzero().flatten().repeat(2)
        x, y = torch.cat([x, x[flip]]), torch.cat([y, y[flip]])
    return x[:, None], (.5+.5*y)[:, None, None]


def inventory(data):
    y = targets(data["real"])
    valid = data["routes"][:, 1:] != 0
    changed = (y.amin(2) < 0) & (y.amax(2) > 0)
    return dict(pairs=int(valid.sum()), firstFlip=int((y[:, :, 0] != 0).sum()),
                comparisons=int(valid.sum())*y.size(2), flips=int((y != 0).sum()),
                reversal=int(changed.sum()), anyFlip=int((y != 0).any(2).sum()))


@torch.no_grad()
def fit(train, scale, gpu=True):
    # 三个版本共享每个种子的开场抽样和随机投影，只改变标签轮数、胜负行的权重。
    a, b = sample(scale, torch.arange(len(scale["x"])), 1, False)
    models = [[], [], []]
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(640, 645):
            g = torch.Generator().manual_seed(64000+seed)
            n = len(train["x"])
            rows = torch.randint(n, (n,), generator=g)
            for heads, (rounds, boost) in zip(models, ((1, False), (1, True), (4, True)), strict=True):
                x, y = sample(train, rows, rounds, boost)
                heads.append(learn(x, y, a, b, seed, card))
        device = card.device if card else "CPU"
    return dict(heads=models, device=device, training=inventory(train))


def margins(heads, x, routes):
    n, _, rounds, _ = x.shape
    outputs = torch.stack([estimate(h, x.flatten(1, 2))[:, :, 0] for h in heads], 1)
    diff = (2*outputs-1).reshape(n, len(heads), 5, rounds)
    # 0号也可能在前五中出现；相同路线的差值必须为零。
    diff = diff.masked_fill((routes[:, None, 1:, None] == 0), 0.)
    return torch.cat([diff.new_zeros(n, len(heads), 1, rounds), diff], 2)


def proposal_features(diff, routes):
    net = diff.mean((1, 3))
    best = net.argmax(1)
    rows = torch.arange(len(net))
    proposed = routes[rows, best]
    values = diff[rows, :, best, :].flatten(1)
    votes = (values > 0).float().mean(1)
    spread = values.std(1, unbiased=False)
    features = torch.stack([votes, net[rows, best], spread], 1)
    return proposed, features


def sigmoid_fit(x, y):
    """只拟合真正提议且一胜一败的配对，岭惩罚抑制小样本的过度自信。"""
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(.001)
    z = torch.cat([torch.ones(len(x), 1), (x-mean)/std], 1).double()
    w = torch.zeros(z.shape[1], dtype=torch.double)
    penalty = torch.diag(w.new_tensor([.1, 4., 4., 4.]))
    for _ in range(12):
        p = (z@w).sigmoid()
        gradient = z.T@(p-y.double())+penalty@w
        hessian = z.T@((p*(1-p))[:, None]*z)+penalty
        w -= torch.linalg.solve(hessian, gradient)
    return dict(mean=mean.tolist(), std=std.tolist(), weight=w.float().tolist())


def confidence(mapping, proposal, x):
    w = x.new_tensor(mapping["weight"])
    z = (x-x.new_tensor(mapping["mean"]))/x.new_tensor(mapping["std"])
    p = (w[0]+(z*w[1:]).sum(1)).sigmoid()
    return p.masked_fill(proposal == 0, 0.)


def vote_bin(votes, proposal):
    return torch.bucketize(votes.contiguous(), votes.new_tensor([.55, .70, .85])).masked_fill(proposal == 0, -1)


def calibration_rows(heads, data):
    proposal, features = proposal_features(margins(heads, data["x"], data["routes"]), data["routes"])
    actual = data["cap"]
    delta = actual[torch.arange(len(proposal)), proposal].int()-actual[:, 0].int()
    return proposal, features, delta


def calibrate(heads, fit_data, check):
    proposal, x, delta = calibration_rows(heads, fit_data)
    flip = delta != 0
    assert flip.any()
    mapping = sigmoid_fit(x[flip], delta[flip] > 0)
    p = confidence(mapping, proposal, x)
    groups = vote_bin(x[:, 0], proposal)
    bins = []
    edges = [0., .55, .70, .85, 1.]
    for j in range(4):
        use = groups == j
        bins.append(dict(low=edges[j], high=edges[j+1], n=int(use.sum()),
                         saved=int((delta[use] > 0).sum()), spoiled=int((delta[use] < 0).sum()),
                         confidence=float(p[use & flip].mean()) if (use & flip).any() else None))
    proposed, x, delta = calibration_rows(heads, check)
    p = confidence(mapping, proposed, x)
    normal = check["normal"]
    wins = int(normal[:, 0].sum())
    harm = normal[:, 0] & ~normal[torch.arange(len(p)), proposed]
    # 只考虑胜负反转时胜算大于一半的提议。按百分之一的步长选门槛。
    grid = torch.arange(50, 101)/100
    accepted = p[None] > grid[:, None]
    lost = (accepted & harm).sum(1)
    net = (accepted*delta).sum(1)
    legal = (20*lost <= wins).nonzero().flatten().tolist()
    j = max(legal, key=lambda i: (int(net[i]), -int(lost[i]), -i))
    return dict(mapping=mapping, bins=bins, flips=int(flip.sum()), cut=float(grid[j]), wins=wins,
                lost=int(lost[j]), proposals=int((proposed != 0).sum()), used=int(accepted[j].sum()), net=int(net[j]))



def matched_random(proposal, accepted, seed):
    """在相同提议集合中抽同样多次放行。抽签不接触故障和判卷信息。"""
    assert not (accepted & (proposal == 0)).any()
    g = torch.Generator().manual_seed(640000+seed)
    chosen = torch.zeros_like(accepted)
    for ids, use, dest in zip(proposal.split(128), accepted.split(128), chosen.split(128), strict=True):
        pool = (ids != 0).nonzero().flatten()
        take = torch.randperm(len(pool), generator=g)[:int(use.sum())]
        dest[pool[take]] = True
    return chosen


def ranking(net, routes, base):
    """旧计划与原前五一起比，落选项保留原顺序。同分优先保留0号。"""
    scores = net.new_empty(base.shape)
    scores.scatter_(1, base, (-2.-torch.arange(base.size(1)).float()).expand_as(base))
    scores.scatter_(1, routes, net)
    # 0号若也在前五，其两处净收益均为零，不能重复占位。
    idx = base.gather(1, (base != 0).int().argsort(dim=1, stable=True))
    order = idx.gather(1, scores.gather(1, idx).argsort(dim=1, descending=True, stable=True))
    return scores, order


def protect(rank, accept):
    scores, order = [a.clone() for a in rank]
    rejected = ~accept & (order[:, 0] != 0)
    part = order[rejected]
    order[rejected] = part.gather(1, (part != 0).int().argsort(dim=1, stable=True))
    scores[rejected, 0] = scores[rejected].amax(1)+1
    return scores, order


def review(cal, diff, routes):
    proposal, x = proposal_features(diff, routes)
    votes = x[:, 0]
    p = confidence(cal["mapping"], proposal, x)
    return dict(proposal=proposal, votes=votes, spread=x[:, 2], confidence=p, accepted=p > cal["cut"],
                bin=vote_bin(votes, proposal))


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, seed, clock=None):
    from lesson63_value import decide as last

    start = perf_counter()
    routes = menu(ref)
    base = ref["order"][:, 8]
    pool = select3(visible["pool"], routes)
    ratios = draw(visible["x"])
    one = pressure(opened, pool, ratios[:, :1], gpu)
    x = paired(visible, ref, routes, one, ratios[:, :1])
    first = margins(model["heads"][2], x, routes)
    single = first.mean((1, 3))
    once = ranking(single, routes, base)
    t1 = perf_counter()
    rest = pressure(opened, pool, ratios[:, 1:], gpu)
    later = paired(visible, ref, routes, rest, ratios[:, 1:])
    diff = torch.cat([first, margins(model["heads"][2], later, routes)], 3)
    repeated = diff.mean((1, 3))
    many = ranking(repeated, routes, base)
    t2 = perf_counter()
    info = review(model["calibration"], diff, routes)
    safe = protect(many, info["accepted"])
    t3 = perf_counter()

    # 另算对照组，不能改变已经锁定的自主选择。
    assert torch.equal(info["proposal"], many[1][:, 0])
    random = matched_random(info["proposal"], info["accepted"], seed)
    control = protect(many, random)
    ordinary, key = [margins(h, x, routes).mean((1, 3)) for h in model["heads"][:2]]
    groups = [ranking(ordinary, routes, base), ranking(key, routes, base), once, many, control, safe]
    old_clock = {}
    old = last(*previous, visible, ref, opened, gpu, seed, old_clock)
    scores, order = [torch.cat([old[k][:, [0, 1, 7, 8, 9]], torch.stack(items, 1)], 1)
                     for k, items in zip(("scores", "order"), zip(*groups), strict=True)]
    if clock is not None:
        clock.update(base=t1-start, more=t2-t1, gate=t3-t2, total=t3-t1,
                     previous=old_clock["base"]+old_clock["total"])
    fields = {k: ref[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank")}
    return dict(**fields, scores=scores, counts=ref["counts"][:, :len(POLICIES)], order=order,
                choice=order[:, :, 0], top5=routes[:, 1:], trialRatios=ratios, stress=torch.cat([one, rest], 2),
                nets=torch.stack([ordinary, key, single, repeated], 1), randomAccept=random,
                priorValues=old["values"], **info)
