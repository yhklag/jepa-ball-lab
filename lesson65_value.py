"""第65课。旧计划始终保留。先选择互补提议，再评估换路能否改变结果、改变后谁会赢。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
import lesson64_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课提议", "上课审核", "直接固定", "直接互补",
            "分解固定", "分解互补", "仅审首条", "审核固定", "联合纠错")


def samples(data, rows):
    """直接净胜、是否一胜一负、正常旧胜损失同批拟合。条件胜率只用有胜负的配对。"""
    routes = data["routes"][rows]
    normal = data["normal"][rows].gather(1, routes)
    loss = normal[:, :1] & ~normal[:, 1:]
    delta = prior.targets(data["real"][rows])
    use = (routes[:, 1:] != 0)[:, :, None].expand_as(delta)
    x = data["x"][rows][use][:, None]
    delta = delta[use]
    flip = delta != 0
    y = torch.stack([.5+.5*delta, flip.float(), loss[:, :, None].expand_as(use)[use].float()], 1)
    return (x, y[:, None]), (x[flip], y[flip, None, :1])


@torch.no_grad()
def fit(train, scale, gpu=True):
    rows = torch.arange(len(train["x"]))
    all_pairs, changed = samples(train, rows)
    a, b = samples(scale, torch.arange(len(scale["x"])))
    models = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(650, 655):
            draw = torch.randint(len(rows), (len(rows),), generator=torch.Generator().manual_seed(65000+seed))
            full, flips = samples(train, draw)
            models.append(dict(all=learn(*full, *a, seed, card), win=learn(*flips, *b, seed, card)))
        device = card.device if card else "CPU"
    return dict(heads=models, device=device, training=dict(pairs=len(all_pairs[0]), flips=len(changed[0]),
                wins=int(changed[1].sum()), openings=len(rows), rounds=train["real"].size(2)))


def menus(routes, diff):
    """固定名单按旧净收益降序。互补名单按每个网络、每轮的正向边际改善贪心添加。"""
    eligible = routes != 0
    mean = diff.mean((1, 3))
    order = mean.masked_fill(~eligible, -torch.inf).argsort(dim=1, descending=True, stable=True)
    fixed = routes.gather(1, order[:, :3])
    assert (fixed != 0).all()
    n = torch.arange(len(routes))
    selected = [order[:, 0]]
    covered = diff[n, :, selected[0]].clamp_min(0)
    for _ in range(2):
        eligible[n, selected[-1]] = False
        delta = (diff-covered[:, :, None]).clamp_min(0).mean((1, 3))
        pos = delta.masked_fill(~eligible, -torch.inf).gather(1, order).argmax(1)
        j = order[n, pos]
        selected.append(j)
        covered = torch.maximum(covered, diff[n, :, j])
    return fixed, routes.gather(1, torch.stack(selected, 1))


def by_id(values, routes):
    # 评分表统一按路线编号取值，重复的0号不能覆盖旧计划的零收益。
    out = values.new_zeros(len(routes), 9)
    return out.scatter_(1, routes, values).index_fill_(1, torch.tensor([0]), 0.)


def pool_means(p, q):
    """以胜负改变概率加权。先平均联合概率，避免把各轮条件胜率等权混合。"""
    flip = p.mean((0, 3))
    win = torch.where(flip > 0, (p*q).mean((0, 3))/flip.clamp_min(1e-12), .5)
    return flip, win, flip*(2*win-1)


def predict(heads, x, routes):
    flat = x.flatten(1, 2)
    both = torch.stack([estimate(h["all"], flat) for h in heads])
    cond = torch.stack([estimate(h["win"], flat) for h in heads])
    direct, p, risk = both.reshape(len(heads), *x.shape[:3], 3).unbind(-1)
    flip, win, net = pool_means(p, cond.reshape_as(p))
    def project(val):
        return by_id(val, routes[:, 1:])
    return dict(direct=project(2*direct.mean((0, 3))-1), flip=project(flip), win=project(win),
                net=project(net), risk=project(risk.mean((0, 3))))


def calibrate(model, previous, data):
    """只在独立的校准开场确定同一套保护代价，不读取新题。"""
    routes = data["routes"]
    diff = prior.margins(previous["heads"][-1], data["x"], routes)
    _, menu = menus(routes, diff)
    scores = predict(model["heads"], data["x"], routes)
    normal, cap = data["normal"], data["cap"]
    wins = int(normal[:, 0].sum())
    n = torch.arange(len(routes))
    best = None
    for penalty in (0., .25, .5, 1., 2., 4.):
        value = scores["net"]-penalty*scores["risk"]
        high, pos = value.gather(1, menu).max(1)
        j = menu[n, pos]
        gain = cap[n, j].int()-cap[:, 0].int()
        harm = normal[:, 0] & ~normal[n, j]
        for i in range(42):
            fee = i/200 if i < 41 else 1.
            keep = high > fee
            lost = int((keep & harm).sum())
            if 20*lost > wins:
                continue
            net = int(gain[keep].sum())
            key = net, -lost, -int(keep.sum())
            if best is None or key > best:
                best = key
                rule = dict(penalty=penalty, fee=fee, n=len(n), wins=wins, lost=lost,
                            net=net, used=int(keep.sum()))
    return rule


def utility(scores, rule):
    out = scores["net"]-rule["penalty"]*scores["risk"]-rule["fee"]
    out[:, 0] = 0
    return out


def rank(scores, menu, fallback):
    """只在当前名单和0号间决策，平分时优先0号，其余同分保留名单原顺序。"""
    ids = torch.cat([torch.zeros_like(menu[:, :1]), menu], 1)
    values = scores.gather(1, ids)
    kept = values.argsort(dim=1, descending=True, stable=True)
    tail = fallback[~(fallback[:, :, None] == ids[:, None]).any(2)].view(len(ids), -1)
    order = torch.cat([ids.gather(1, kept), tail], 1)
    out = scores.new_full(scores.shape, -10.)
    out.scatter_(1, ids, values)
    return out, order


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    """同一套开场和八轮预演。第64课的提议和审核只做对照，不参与新策略的选择。"""
    start = perf_counter()
    routes = prior.menu(ref)
    base = ref["order"][:, 8]
    pool = prior.select3(visible["pool"], routes)
    ratios = prior.draw(visible["x"])
    parts = []
    for r in (ratios[:, :1], ratios[:, 1:]):
        stress = prior.pressure(opened, pool, r, gpu)
        x = prior.paired(visible, ref, routes, stress, r)
        parts.append((stress, x, prior.margins(previous["heads"][-1], x, routes)))
    diff = torch.cat([p[2] for p in parts], 3)
    means = diff.mean((1, 3))
    original = prior.ranking(means, routes, base)
    t0 = perf_counter()
    fixed, diverse = menus(routes, diff)
    t1 = perf_counter()
    values = predict(model["heads"], torch.cat([p[1] for p in parts], 2), routes)
    t2 = perf_counter()
    score = utility(values, model["calibration"])
    final = rank(score, diverse, original[1])
    t3 = perf_counter()

    guard = prior.review(previous["calibration"], diff, routes)
    old = prior.protect(original, guard["accepted"])
    t4 = perf_counter()
    if clock is not None:
        clock.update(base=t0-start+t4-t3, menu=t1-t0, infer=t2-t1, guard=t3-t2,
                     oldGate=t4-t3, total=t3-t0-(t4-t3))
    groups = [original, old]
    for k in ("direct", "net"):
        groups.extend(rank(values[k], m, original[1]) for m in (fixed, diverse))
    groups.extend([rank(score, fixed[:, :1], original[1]), rank(score, fixed, original[1]), final])
    scores, order = [torch.cat([ref[k][:, :2], torch.stack(parts, 1)], 1)
                     for k, parts in zip(("scores", "order"), zip(*groups), strict=True)]
    fields = {k: ref[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank")}
    assert torch.equal(order[:, 2, 0], guard["proposal"])
    return dict(**fields, scores=scores, counts=ref["counts"][:, :len(POLICIES)], order=order,
                choice=order[:, :, 0], top5=routes[:, 1:], trialRatios=ratios,
                stress=torch.cat([p[0] for p in parts], 2), proposal=guard["proposal"], prior=by_id(means, routes),
                fixed=fixed, diverse=diverse, **values, utility=score)
