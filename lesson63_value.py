"""第63课。从真实胜负学习追加计算的价值、行动的最终收益和退回旧计划的条件。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

import lesson62_value as old
from lesson52_net import Trainer
from lesson55_value import learn, estimate

POLICIES = ("完整旧计划", "放行即用", "第60课首选", "第62课保护", "固定前三", "固定前五",
            "等量随机", "学习搜索价值", "最终收益排序", "分条件保护")


def draw_budget(expand, seed):
    """在每个128行的区块内无放回分配同样多的加测名额。完全不读取考题的故障标记。"""
    g = torch.Generator().manual_seed(630000+seed)
    out = torch.zeros_like(expand)
    for part, dest in zip(expand.split(128), out.split(128), strict=True):
        dest[torch.randperm(len(part), generator=g)[:int(part.sum())]] = True
    return out


def predict(heads, x):
    return torch.stack([estimate(head, x) for head in heads]).mean(0)


def table(previous, visible, ref, top, stress):
    data = old.describe(visible, ref, top, stress)
    info = old.estimates(previous["heads"], data)
    equal = old.values(info, False, False)
    return data, info, equal


def gate_features(first, data, info, equal):
    # 后两项只有原先的两轮粗测。额外八轮的排名和结果都不可见。
    proxy = torch.cat([info[k][:, :5] for k in ("raw", "corrected", "nets")], 2)
    win = equal[:, :3].argmax(1)
    row = torch.arange(len(win))
    leader = proxy[row, win]
    nearest = equal[:, 3:5].amax(1)-equal[:, :3].amax(1)
    summary = torch.stack([old.uncertainty(first), nearest, first.std(2).mean(1)], 1)
    return torch.cat([summary, leader, proxy[:, 3:5].flatten(1),
                      data["base"][:, 0, :16]], 1)[:, None]


def before(previous, visible, ref, top, first):
    cheap = old.take(ref["caps"], top[:, 3:5]).repeat(1, 1, 4)
    data, info, equal = table(previous, visible, ref, top, torch.cat([first, cheap], 1))
    return gate_features(first, data, info, equal), equal


def outcomes(data, info):
    # 每个候选只看本身、原第一和始终可用的廉价0号特征。不开后两条时不会影响前三。
    return torch.cat([data["base"], info["corrected"], info["nets"],
                      info["raw"][:, -1:].expand(-1, 6, -1)], 2)


def example(previous, visible, ref, stress, strict, proof):
    top = ref["order"][:, 8, :5]
    x, cheap = before(previous, visible, ref, top, stress[:, :3])
    data, info, score = table(previous, visible, ref, top, stress)
    torch.testing.assert_close(cheap[:, :3], score[:, :3])
    normal, cap = strict[:, :2].unbind(1)
    labels = torch.stack([normal, cap, normal & proof & cap, normal[:, :1] & ~normal], 2)
    y = torch.cat([old.take(labels, top), labels[:, :1]], 1)
    three = score[:, :3].argmax(1)
    five = score[:, :5].argmax(1)
    rows = torch.arange(len(x))
    delta = y[rows, five, 1].float()-y[rows, three, 1].float()
    # 对模拟限幅分最优与综合提议不一致的开场额外训练一次；仅用可见分数决定权重。
    conflict = (info["corrected"][:, :5, 1]+info["nets"][:, :5, 1]).argmax(1) != five
    return dict(x=x, z=outcomes(data, info), delta=delta, y=y.float(), conflict=conflict, top=top)


def search(heads, x):
    # 学习有符号的 +1、0、-1。映射到单位区间拟合后恢复净胜局单位。
    return 2*predict(heads, x)[:, 0, 0]-1


def utility(values):
    return (values[:, :, :3].sum(2)+values[:, :, 1])/4


def propose(prediction, top, expand):
    scores = utility(prediction)
    which, edge = old.protect(scores, top, expand)
    row = torch.arange(len(which))
    proposal = top[row, which]
    risk = prediction[row, which, 3].masked_fill(proposal == 0, 0.)
    return scores, which, proposal, edge, risk


def calibrate(prediction, cal, expand):
    _, which, proposal, edge, risk = propose(prediction, cal["top"], expand)
    row = torch.arange(len(which))
    new, keep = cal["y"][row, which, :3], cal["y"][:, -1, :3]
    eligible = proposal != 0
    boundary = float(risk[eligible].median()) if eligible.any() else 0.
    high = risk > boundary
    # 只用校准题选两档门槛。高风险要求至少同等优势。旧计划正常胜局最多损失5%。
    grid = torch.arange(0, 1.01, .01)
    lo, hi = torch.triu_indices(len(grid), len(grid))
    take = (edge[None] > torch.where(high[None], grid[hi, None], grid[lo, None])) & eligible[None]
    gains = new-keep
    wins = int(keep[:, 0].sum())
    lost = (take & (gains[:, 0] < 0)).sum(1)
    value = (take*(gains.sum(1)+gains[:, 1])).sum(1)
    valid = (20*lost <= wins).nonzero().flatten().tolist()
    def key(i):
        return int(value[i]), -int(lost[i]), -int(lo[i]+hi[i])

    # 两档允许相等时可能退化为单一门槛。保留最佳统一门槛作为配对对照，
    # 分档实验要求门槛至少差一个网格单位（1个百分点）。
    shared = max((i for i in valid if lo[i] == hi[i]), key=key)
    distinct = [i for i in valid if lo[i] < hi[i]]
    j = max(distinct, key=key) if distinct else shared
    return dict(riskCut=boundary, cuts=[float(grid[lo[j]]), float(grid[hi[j]])],
                wins=wins, lost=int(lost[j]), used=int(take[j].sum()), delta=int(value[j]),
                uniform=float(grid[lo[shared]]), uniformDelta=int(value[shared]), uniformLost=int(lost[shared]))


def distribution(data):
    gain = data["delta"]
    return dict(won=int((gain > 0).sum()), lost=int((gain < 0).sum()), tied=int((gain == 0).sum()),
                conflicts=int(data["conflict"].sum()))


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    gates, heads = [], []
    target = (.5+.5*train["delta"])[:, None, None]
    validation = (.5+.5*cal["delta"])[:, None, None]
    more = torch.cat([torch.arange(len(target)), train["conflict"].nonzero().flatten()])
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(630, 635):
            rng = torch.Generator().manual_seed(seed+63000)
            i = torch.randint(len(target), (len(target),), generator=rng)
            gates.append(learn(train["x"][i], target[i], cal["x"], validation, seed, card))
            j = more[torch.randint(len(more), (len(more),), generator=rng)]
            heads.append(learn(train["z"][j], train["y"][j], cal["z"], cal["y"], seed, card))
        device = card.device if card else "CPU"
    expand = search(gates, cal["x"]) > 0
    guard = calibrate(predict(heads, cal["z"]), cal, expand)
    return dict(device=device, gates=gates, heads=heads, threshold=0., calibration=guard,
                labels=distribution(train), validation=distribution(cal), samples=len(target),
                expanded=int(expand.sum()), calibrationNet=int(cal["delta"][expand].sum()))


def protect(model, prediction, top, base, expand):
    scores, _, proposal, edge, risk = propose(prediction, top, expand)
    guard = model["calibration"]
    cut = scores.new_tensor(guard["cuts"])[(risk > guard["riskCut"]).long()]
    safe, proposed, margin = old.guarded(scores, base, expand, cut)
    assert torch.equal(proposal, proposed) and torch.equal(margin, edge)
    return safe, dict(edge=edge, risk=risk, proposal=proposal, cut=cut,
                      uniform=torch.where(edge > guard["uniform"], proposal, 0))


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, seed, clock=None):
    start = perf_counter()
    base = ref["order"][:, 8]
    top = base[:, :5]
    ratios = old.draw(visible["x"])
    pool = old.take(visible["pool"], top)
    first = old.pressure(opened, pool[:, :3], ratios, gpu)
    off = torch.zeros(len(top), dtype=torch.bool)
    cheap = old.take(ref["caps"], top[:, 3:]).repeat(1, 1, 4)
    data, info, equal = table(previous, visible, ref, top, torch.cat([first, cheap], 1))
    three = old.ranked(equal, base, off)
    t0 = perf_counter()
    x = gate_features(first, data, info, equal)
    voi = search(model["gates"], x)
    expand = voi > model["threshold"]
    t1 = perf_counter()
    extra = old.extend(opened, pool[:, 3:], ratios, expand, gpu)
    if expand.any():
        stress = torch.cat([first, torch.where(expand[:, None, None], extra, cheap)], 1)
        data, info, equal = table(previous, visible, ref, top, stress)
    adaptive = old.ranked(equal, base, expand)
    t2 = perf_counter()
    prediction = predict(model["heads"], outcomes(data, info))
    direct = old.ranked(utility(prediction), base, expand)
    t3 = perf_counter()
    safe, guard = protect(model, prediction, top, base, expand)
    t4 = perf_counter()

    # 自主组已封存。固定五条、等量随机和第62课对照共享独立完整加测，另行计时。
    full = old.pressure(opened, pool[:, 3:], ratios, gpu)
    stress = torch.cat([first, full], 1)
    _, control, score = table(previous, visible, ref, top, stress)
    five = old.ranked(score, base, ~off)
    t5 = perf_counter()
    random = draw_budget(expand, seed)
    matched = old.ranked(score, base, random)
    uncertain = old.uncertainty(first)
    last, _, _ = old.guarded(old.values(control, True, True), base,
                             uncertain > previous["threshold"], previous["cut"])
    torch.testing.assert_close(full[expand], extra[expand], atol=1e-6, rtol=0)
    assert torch.equal(adaptive[1], torch.where(expand[:, None], five[1], three[1]))
    groups = [last, three, five, matched, adaptive, direct, safe]
    scores, order = [torch.cat([ref[k][:, [0, 1, 8]], torch.stack(items, 1)], 1)
                     for k, items in zip(("scores", "order"), zip(*groups), strict=True)]
    if clock is not None:
        clock.update(base=t0-start, gate=t1-t0, more=t2-t1, infer=t3-t2, protect=t4-t3,
                     total=t4-t0, control=t5-t4, expanded=int(expand.sum()))
    keep = {k: ref[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank")}
    return dict(**keep, scores=scores, counts=ref["counts"][:, :len(POLICIES)], order=order, choice=order[:, :, 0],
                top5=top, stress=stress, trialRatios=ratios, uncertainty=uncertain, expand=expand,
                randomExpand=random, voi=voi, values=prediction[:, :, :3], **guard)
