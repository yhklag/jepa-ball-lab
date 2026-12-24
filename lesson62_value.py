"""第62课。只由前三条的同条件预演决定是否追加两条，真实结果只用于拟合或判卷。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson51_world import chunk, observed
from lesson52_net import Trainer
from lesson55_value import learn, estimate
from lesson59_value import features, predictions
from lesson60_value import predict, shortlist
from lesson61_value import decide as review, draw, pressure, select3 as take

POLICIES = ("完整旧计划", "放行即用", "第60课首选", "第61课复核", "固定前三", "固定前五",
            "按需扩展", "分条件收益", "偏差纠正", "旧计划保护")


def uncertainty(stress):
    """一轮一票，并列平分。投票分散和领先微弱都能触发扩展。"""
    top = stress[:, :3].clamp(0, 1)
    wins = (top == top.amax(1, keepdim=True)).float()
    share = (wins/wins.sum(1, keepdim=True)).mean(2).amax(1)
    first, second = top.topk(2, dim=1).values.unbind(1)
    return 1-.5*(share+(first-second).mean(1))


def extend(opened, pool, ratios, expand, gpu):
    """只把入选行的可见前缀送去追加推演，不提交其余行或真实挡板。"""
    rows = expand.nonzero().flatten()
    result = pool.new_zeros(len(pool), 2, 8)
    if len(rows):
        p, v, _, state, reached = chunk(observed(opened), rows)
        sub = (None, None, p, v, opened[4][rows], None, [state], None,
               [x[rows] for x in opened[8]], None, reached)
        result[rows] = pressure(sub, pool[rows], ratios[rows], gpu)
    return result


def describe(visible, ref, top, stress):
    # 第六个位置是0号的低成本备用估计。它复用原有的两次限幅，不消耗新推演。
    routes = torch.cat([top, torch.zeros_like(top[:, :1])], 1)
    x = torch.cat([features(visible["x"], ref), ref["estimates"], ref["conditional"],
                   ref["rank"][..., None]], 2)
    normal, proof = [take(ref[k], routes).clamp(0, 1) for k in ("normal", "same")]
    cap = torch.cat([stress.mean(2), ref["caps"][:, :1].mean(2)], 1).clamp(0, 1)
    proxy = torch.stack([normal, cap, torch.minimum(torch.minimum(normal, proof), cap)], 2)
    spread = torch.cat([stress.std(2, unbiased=False), ref["caps"][:, :1].std(2, unbiased=False)], 1)
    rank = torch.eye(6).expand(len(top), -1, -1)
    base = torch.cat([take(x, routes), proxy, spread[..., None], rank], 2)
    return dict(base=base, raw=proxy)


def example(visible, ref, opened, strict, proof, prior, gpu):
    x = features(visible["x"], ref)
    allowed = ref["state"] == 2
    rank = predictions(prior[0]["models"], x, allowed)["rank"]
    out = predict(prior[1]["models"], x, rank, torch.arange(9) < 8+allowed[:, None])
    scores = out["conditional"].mean(2).masked_fill(~shortlist(out["diverse"], 5), -torch.inf)
    top = scores.argsort(dim=1, descending=True, stable=True)[:, :5]
    stress = pressure(opened, take(visible["pool"], top), draw(visible["x"]), gpu)
    data = describe(visible, dict(ref, **out, rank=rank), top, stress)
    normal, cap = strict[:, :2].unbind(1)
    y = torch.stack([normal, cap, normal & proof & cap], 2)
    return dict(**data, top5=top, uncertainty=uncertainty(stress),
                y=torch.cat([take(y, top), y[:, :1]], 1))


def paired(base):
    # 每个挑战者和原第一名独立配对，避免未开放的名次影响前三条分数。
    return torch.cat([base[:, 1:], base[:, 1:, 16:]-base[:, :1, 16:]], 2)


def targets(y):
    return torch.cat([y[:, 1:] & ~y[:, :1], ~y[:, 1:] & y[:, :1]], 2).float()


def residual_labels(data):
    # 仿真误差有正有负，映射到 [0,1] 后再拟合，不把高估的部分裁掉。
    return .5+.5*(data["y"].float()-data["raw"])


def estimates(heads, data):
    base, raw = data["base"], data["raw"]
    pair = paired(base)
    duel, bias = [torch.stack([estimate(h[name], x) for h in heads]).mean(0)
                  for name, x in (("duel", pair), ("bias", base))]
    gain, loss = duel.chunk(2, 2)
    net = (gain-loss)/(gain+loss).clamp_min(1)
    nets = torch.cat([torch.zeros_like(net[:, :1]), net], 1)
    corrected = (raw+2*bias-1).clamp(0, 1)
    return dict(nets=nets, corrected=corrected, raw=raw)


def values(info, corrected, weighted):
    y = info["corrected" if corrected else "raw"]
    d = .5*(info["nets"]+y-y[:, :1])
    return (d.sum(2)+d[:, :, 1])/4 if weighted else d.mean(2)


def protect(score, top, expand):
    allowed = (torch.arange(5) < 3) | expand[:, None]
    best, which = score[:, :5].masked_fill(~allowed, -torch.inf).max(1)
    old = top == 0
    safe = torch.where((allowed & old).any(1), old.long().argmax(1), 5)
    edge = best-score[torch.arange(len(top)), safe]
    return which, edge


def calibrate(info, cal, expand):
    """在独立校准集先限制旧胜损失，再按正常、限幅、三关全过的 1:2:1 总分选择门槛。"""
    chosen, edge = protect(values(info, True, True), cal["top5"], expand)
    y = cal["y"]
    old = y[:, -1]
    grid = torch.cat([edge.new_zeros(1), edge[edge > 0].unique()])
    use = edge[None] > grid[:, None]
    proposed = y[torch.arange(len(y)), chosen]
    won = torch.where(use[..., None], proposed[None], old[None])
    lost = (old[None, :, 0] & ~won[:, :, 0]).sum(1)
    delta = (won.int()-old[None].int())
    total = delta.sum((1, 2))+delta[:, :, 1].sum(1)
    legal = (20*lost <= old[:, 0].sum()).nonzero().flatten().tolist()
    i = max(legal, key=lambda j: (int(total[j]), -int(lost[j]), float(grid[j])))
    return dict(cut=float(grid[i]), lost=int(lost[i]), wins=int(old[:, 0].sum()), delta=int(total[i]),
                used=int((use[i] & (cal["top5"].gather(1, chosen[:, None])[:, 0] != 0)).sum()))


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    a, b = paired(train["base"]), paired(cal["base"])
    y, z = targets(train["y"]), targets(cal["y"])
    u, v = residual_labels(train), residual_labels(cal)
    heads = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(620, 625):
            rows = torch.randint(len(a), (len(a),), generator=torch.Generator().manual_seed(seed+10000))
            duel = learn(a[rows], y[rows], b, z, seed, card)
            bias = learn(train["base"][rows], u[rows], cal["base"], v, seed, card)
            heads.append(dict(duel=duel, bias=bias))
        device = card.device if card else "CPU"
    threshold = float(cal["uncertainty"].quantile(.5))
    gate = calibrate(estimates(heads, cal), cal, cal["uncertainty"] > threshold)
    return dict(heads=heads, threshold=threshold, cut=gate["cut"], calibration=gate, device=device,
                samples=len(a), validation=len(b))


def ranked(score, base, expand):
    """只重排开放的前缀。差分平手时按原名次，未看过的尾部不参与重排。"""
    allowed = (torch.arange(5) < 3) | expand[:, None]
    front = score[:, :5].masked_fill(~allowed, -2.)
    order = torch.cat([base[:, :5].gather(1, front.argsort(dim=1, descending=True, stable=True)),
                       base[:, 5:]], 1)
    scores = torch.empty_like(base, dtype=torch.float)
    scores.scatter_(1, base, (-3.-torch.arange(9).float()).expand_as(base))
    scores.scatter_(1, base[:, :5], front)
    return scores, order


def guarded(score, base, expand, cut):
    which, edge = protect(score, base[:, :5], expand)
    proposals = base.gather(1, which[:, None])[:, 0]
    scores, order = ranked(score, base, expand)
    keep = edge <= cut
    # 保护组一旦触发退路，把0号移到首位，其他名次顺序不变。
    rows = order[keep]
    order[keep] = rows.gather(1, (rows != 0).int().argsort(dim=1, stable=True))
    scores[keep, 0] = scores[keep].amax(1)+1
    return (scores, order), proposals, edge


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    start = perf_counter()
    baseline = review(previous, visible, ref, opened, gpu)
    t0 = perf_counter()
    base = ref["order"][:, 8]
    top = base[:, :5]
    stress, ratios = baseline["stress"], baseline["trialRatios"]
    uncertainty_score = uncertainty(stress)
    expand = uncertainty_score > model["threshold"]
    extra = take(visible["pool"], top[:, 3:])
    t1 = perf_counter()
    more = extend(opened, extra, ratios, expand, gpu)
    t2 = perf_counter()
    data = describe(visible, ref, top, torch.cat([stress, more], 1))
    info = estimates(model["heads"], data)
    equal, weighted, corrected = [values(info, a, b) for a, b in ((False, False), (False, True), (True, True))]
    adaptive = [ranked(s, base, expand) for s in (equal, weighted, corrected)]
    safe, proposal, edge = guarded(corrected, base, expand, model["cut"])
    t3 = perf_counter()

    # 到这里自主决策均已锁定。固定五条对照独立提交全部开场，额外耗时不归给自主组。
    all_rows = torch.ones_like(expand)
    full = pressure(opened, extra, ratios, gpu)
    t4 = perf_counter()
    torch.testing.assert_close(full[expand], more[expand], atol=1e-6, rtol=0)
    five = torch.cat([stress, full], 1)
    control = estimates(model["heads"], describe(visible, ref, top, five))
    fixed = values(control, False, False)
    groups = [ranked(equal, base, ~all_rows), ranked(fixed, base, all_rows), *adaptive, safe]
    scores, order = [torch.cat([baseline[k][:, [0, 1, 2, 8]], torch.stack(items, 1)], 1)
                     for k, items in zip(("scores", "order"), zip(*groups), strict=True)]
    assert torch.equal(order[:, 6, 0], torch.where(expand, order[:, 5, 0], order[:, 4, 0]))
    if clock is not None:
        clock.update(base=t0-start, gate=t1-t0, more=t2-t1, infer=t3-t2, total=t3-t0, control=t4-t3,
                     expanded=int(expand.sum()))
    kept = {k: ref[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank")}
    return dict(**kept, scores=scores, counts=ref["counts"][:, :len(POLICIES)], order=order,
                choice=order[:, :, 0], top5=top, stress=five, trialRatios=ratios, uncertainty=uncertainty_score,
                expand=expand, edge=edge, proposal=proposal, **{k: x[:, :5] for k, x in control.items()})
