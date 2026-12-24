"""第61课。只在第60课分条件排序的前三条中复核，正式故障和成绩不进入决策。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
from lesson56_world import matched
from lesson59_value import features, predictions
from lesson60_value import predict, shortlist

POLICIES = ("完整旧计划", "放行即用", "第60课首选", "逐条比较", "三条联合", "追加一次压力",
            "追加八次压力", "直接净收益", "自主复核")


def draw(x):
    # 每局以可见开场固定随机数。八个区间各抽一次，随机打乱，一次组复用首抽。
    key = (x[:, 0, [3, 4, 7, 8]]*3200).round().long() @ torch.tensor([1, 3201, 3201**2, 3201**3])
    rows = []
    for s in key.tolist():
        g = torch.Generator().manual_seed(s+61000000)
        rows.append((torch.randperm(8, generator=g)+torch.rand(8, generator=g))/8)
    return .35+.35*torch.stack(rows)


def pressure(opened, pool, ratios, gpu):
    # 一行三条路线在同一假想现场接受相同力度，返回代理分。
    return torch.stack([matched(opened, pool, torch.stack([r, torch.zeros_like(r)], 1), gpu)
                        for r in ratios.unbind(1)], 2)


def select3(x, top):
    return x[torch.arange(len(x))[:, None], top]


def observe(visible, ref, opened, gpu, clock=None):
    t = perf_counter()
    top = ref["order"][:, 8, :3]
    pool = select3(visible["pool"], top)
    ratios = draw(visible["x"])
    one = pressure(opened, pool, ratios[:, :1], gpu)
    t1 = perf_counter()
    other = pressure(opened, pool, ratios[:, 1:], gpu)
    t2 = perf_counter()
    if clock is not None:
        clock.update(first=t1-t, more=t2-t1)
    x = torch.cat([features(visible["x"], ref), ref["estimates"], ref["conditional"], ref["rank"][..., None]], 2)
    return dict(x=select3(x, top), top3=top, trialRatios=ratios, stress=torch.cat([one, other], 2))


def example(visible, ref, opened, strict, proof, prior, gpu):
    """用更早的独立题重建第60课前三，按原顺序摘出三条实际执行标签。"""
    x = features(visible["x"], ref)
    allowed = ref["state"] == 2
    rank = predictions(prior[0]["models"], x, allowed)["rank"]
    out = predict(prior[1]["models"], x, rank, torch.arange(9) < 8+allowed[:, None])
    scores = out["conditional"].mean(2).masked_fill(~shortlist(out["diverse"], 5), -torch.inf)
    order = scores.argsort(dim=1, descending=True, stable=True)
    r = dict(ref, **out, rank=rank, order=order[:, None].expand(-1, 9, -1))
    batch = observe(visible, r, opened, gpu)
    normal, cap = strict[:, :2].unbind(1)
    outcomes = torch.stack([normal, cap, normal & proof & cap], 2)
    return dict(**batch, y=select3(outcomes, batch["top3"]))


def inputs_for(data):
    x, scores = data["x"], data["stress"]
    eye = torch.eye(3).expand(len(x), -1, -1)
    # 后两条依原始名次排列，每条都看见另外两条的相对特征。保留同维度空位作消融。
    base = torch.cat([x, eye], 2)
    others = torch.tensor([[1, 2], [0, 2], [0, 1]])
    delta = (x[:, others, 16:]-x[:, :, None, 16:]).flatten(2)
    joint = torch.cat([base, delta], 2)
    single = torch.cat([base, torch.zeros_like(delta)], 2)

    def summary(k):
        s = scores[:, :, :k]
        rel = s-s.amax(1, keepdim=True)
        return torch.stack([s.mean(2), s.amin(2), s.amax(2), s.std(2, unbiased=False),
                            rel.mean(2), rel.amin(2), (rel == 0).float().mean(2),
                            (s-s[:, :1]).mean(2)], 2)

    one, many = summary(1), summary(8)
    blank = torch.zeros_like(one)
    return [torch.cat([a, b], 2) for a, b in ((single, blank), (joint, blank), (joint, one), (joint, many))]


def effects(y):
    gains = y[:, 1:] & ~y[:, :1]
    losses = ~y[:, 1:] & y[:, :1]
    return torch.stack([gains, losses], 3).float().flatten(2)


def predict_effect(heads, joint):
    prob = torch.stack([estimate(h, joint[:, 1:]) for h in heads]).mean(0).view(len(joint), 2, 3, 2)
    prob = prob/prob.sum(3, keepdim=True).clamp_min(1)
    gain, loss = prob.mean(2).unbind(2)
    return dict(gain=gain, loss=loss, net=gain-loss)


def calibrate(net, y):
    # 在校准集最大化三个实际计分项的总净收益，最多改坏原首选正常胜场的 5%。
    value, rival = net.max(1)
    original = y[:, 0]
    n = torch.arange(len(y))
    options = []
    for cut in torch.cat([value.new_zeros(1), value[value > 0].unique()]):
        use = value > cut
        won = y[n, torch.where(use, rival+1, 0)]
        spoiled = int((original[:, 0] & ~won[:, 0]).sum())
        if 20*spoiled <= int(original[:, 0].sum()):
            options.append(dict(cut=float(cut), changed=int(use.sum()), spoiled=spoiled,
                                wins=int(original[:, 0].sum()), delta=int(won.sum()-original.sum())))
    return max(options, key=lambda e: (e["delta"], -e["spoiled"], -e["changed"], -e["cut"]))


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    a, b = inputs_for(train), inputs_for(cal)
    y, z = train["y"], cal["y"]
    with closing(Trainer()) if gpu else nullcontext() as card:
        def ensemble(x, target, test, check):
            return [learn(x, target, test, check, seed, card) for seed in range(610, 615)]

        heads = [ensemble(x, y.float(), test, z.float()) for x, test in zip(a, b, strict=True)]
        reviewers = ensemble(a[-1][:, 1:], effects(y), b[-1][:, 1:], effects(z))
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    gate = calibrate(predict_effect(reviewers, b[-1])["net"], z)
    return dict(heads=heads, reviewers=reviewers, cut=gate["cut"], calibration=gate, device=device,
                samples=len(y), validation=len(z))


def rerank(ref, data, estimates, net, cut):
    # 平手按原名次，拒绝时把原首选排在两个挑战者前。其余名次完全保留。
    n = len(net)
    raw = torch.cat([net.new_zeros(n, 1), net], 1)
    guarded = raw.clone()
    guarded[:, 0] = cut
    values = torch.stack([*estimates, raw, guarded], 1)
    top = data["top3"][:, None].expand(-1, len(estimates)+2, -1)
    front = top.gather(2, values.argsort(dim=2, descending=True, stable=True))
    base = ref["order"][:, 8:9].expand(-1, len(estimates)+2, -1)
    order = torch.cat([ref["order"][:, [0, 1, 8]], torch.cat([front, base[:, :, 3:]], 2)], 1)
    # scores 只显示前三名的实际分值，未参加复核的条目依次置后。
    rest = -2.-torch.arange(9).float()
    scores = torch.empty_like(base, dtype=torch.float).scatter_(2, base, rest.expand_as(base))
    scores.scatter_(2, top, values)
    scores = torch.cat([ref["scores"][:, [0, 1, 8]], scores], 1)
    counts = ref["counts"][:, :len(POLICIES)]
    return dict(scores=scores, order=order, counts=counts, choice=order[:, :, 0])


@torch.no_grad()
def decide(model, visible, ref, opened, gpu, clock=None):
    start = perf_counter()
    data = observe(visible, ref, opened, gpu, clock)
    inputs = inputs_for(data)
    estimates = [torch.stack([estimate(h, x) for h in group]).mean((0, 3))
                 for group, x in zip(model["heads"], inputs, strict=True)]
    effect = predict_effect(model["reviewers"], inputs[-1])
    ranks = rerank(ref, data, estimates, effect["net"], model["cut"])
    kept = {k: ref[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank")}
    if clock is not None:
        clock["total"] = perf_counter()-start
        clock["infer"] = clock["total"]-clock["first"]-clock["more"]
    return dict(**kept, **ranks, **effect, **{k: data[k] for k in ("top3", "trialRatios", "stress")})
