"""第66课。预判旧计划的限幅失败，按正常与限幅的配对结果学习针对性救援。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
import lesson64_value as trials
import lesson65_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课分解", "上课审核", "固定失败率", "预判风险",
            "分类救援", "固定保护", "动态保护")


def old_input(x):
    """从第64课配对特征还原0号，不用备选的实际结果或真实挡板。"""
    pair = x[:, 0]
    # 前16维是共用开场，随后是路线特征和相对0号的差，末6维是压力测试。
    width = (pair.size(-1)-16-6)//2
    act, delta = pair[..., 16:-6].split(width, -1)
    return torch.cat([pair[..., :16], act-delta, pair[..., -6:-4]], -1)


def samples(data, rows):
    x, actual = data["x"][rows], data["real"][rows].bool()
    fail = ~actual[:, 0]
    fragile = fail & data["normal"][rows, :1]
    both = fail & ~fragile
    old = old_input(x)
    valid = (data["routes"][rows, 1:] != 0)[:, :, None]

    def routes(which, label):
        take = valid & which[:, None]
        return x[take][:, None], label[take][:, None, None].float()

    alt = actual[:, 1:]
    return dict(fail=(old, fail[..., None].float()),
                fragile=(old[fail][:, None], fragile[fail][:, None, None].float()),
                pooled=routes(fail, alt), bothSave=routes(both, alt),
                capSave=routes(fragile, alt), harm=routes(~fail, ~alt))


@torch.no_grad()
def fit(train, scale, gpu=True):
    rows = torch.arange(len(train["x"]))
    full = samples(train, rows)
    check = samples(scale, torch.arange(len(scale["x"])))
    info = {k: dict(n=y.numel(), positive=int(y.sum())) for k, (_, y) in full.items()}
    models = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(660, 665):
            g = torch.Generator().manual_seed(66000+seed)
            boot = samples(train, torch.randint(len(rows), (len(rows),), generator=g))
            models.append({k: learn(*part, *check[k], seed, card) for k, part in boot.items()})
        device = card.device if card else "CPU"
    return dict(heads=models, device=device, baseFail=float(full["fail"][1].mean()),
                training=dict(openings=len(rows), rounds=train["real"].size(2), **info))


def mix(fail, fragile, pooled, both, cap, harm, base):
    """按模型、轮次先算联合概率，再平均。仅用于展示的条件概率按事件频率还原。"""
    def avg(t):
        return t.mean((0, -1))

    both_mass = fail*(1-fragile)
    cap_mass = fail*fragile
    rescued = avg(both_mass*both+cap_mass*cap)
    lost = avg((1-fail)*harm)

    def conditional(weight, p):
        return avg(weight*p)/avg(weight).clamp_min(1e-12)

    f = avg(fail).squeeze(1)
    return dict(fail=f, fragile=conditional(fail, fragile).squeeze(1),
                bothSave=conditional(both_mass, both), capSave=conditional(cap_mass, cap),
                harm=conditional(1-fail, harm), rescue=rescued, spoil=lost, gain=rescued-lost,
                flatGain=avg(base*pooled-(1-base)*harm), pooledGain=avg(fail*pooled)-lost,
                weight=((1-f)/(1-base)).clamp(0, 2))


def predict(model, x, routes):
    old = old_input(x)
    flat = x.flatten(1, 2)

    def head(key, features, count):
        return torch.stack([estimate(h[key], features).reshape(len(x), count, x.size(2))
                            for h in model["heads"]])

    result = mix(head("fail", old, 1), head("fragile", old, 1), head("pooled", flat, 5),
                 head("bothSave", flat, 5), head("capSave", flat, 5), head("harm", flat, 5),
                 model["baseFail"])
    return {k: prior.by_id(v, routes[:, 1:]) if v.ndim == 2 else v for k, v in result.items()}


def protect(values, risk, rule):
    cost = rule["penalty"]*risk+rule["fee"]
    fixed = values["gain"]-cost
    dynamic = values["gain"]-cost*values["weight"][:, None]
    fixed[:, 0] = dynamic[:, 0] = 0.
    return fixed, dynamic


def calibrate(model, previous, data):
    """两组共用同一对系数，均须满足正常旧胜损失不超过5%。仅在校准集选一次。"""
    earlier, last = previous
    routes, x = data["routes"], data["x"]
    diff = trials.margins(earlier["heads"][-1], x, routes)
    _, menu = prior.menus(routes, diff)
    risk = prior.predict(last["heads"], x, routes)["risk"]
    values = predict(model, x, routes)
    normal, cap = data["normal"], data["cap"]
    wins = int(normal[:, 0].sum())
    n = torch.arange(len(routes))
    best = None
    for penalty in (0., .125, .25, .5, 1., 2., 4.):
        for fee in [i/200 for i in range(41)]+[1.]:
            rule = dict(penalty=penalty, fee=fee)
            outcomes = []
            for scores in protect(values, risk, rule):
                high, pos = scores.gather(1, menu).max(1)
                j = torch.where(high > 0, menu[n, pos], 0)
                lost = int((normal[:, 0] & ~normal[n, j]).sum())
                net = int(cap[n, j].sum()-cap[:, 0].sum())
                outcomes.append(dict(net=net, lost=lost, used=int((j != 0).sum())))
            if any(20*a["lost"] > wins for a in outcomes):
                continue
            key = tuple(sum(sign*a[k] for a in outcomes) for k, sign in (("net", 1), ("lost", -1), ("used", -1)))
            if best is None or key > best:
                best = key
                choice = dict(**rule, n=len(n), wins=wins, fixed=outcomes[0], dynamic=outcomes[1])
    return choice


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    """共享第65课的压力测试、互补名单和正常旧胜损失估计。固定选择后才判卷。"""
    last_clock = {}
    old = prior.decide(previous[1], previous[0], visible, ref, opened, gpu, last_clock)
    start = perf_counter()
    routes = trials.menu(ref)
    x = trials.paired(visible, ref, routes, old["stress"], old["trialRatios"])
    values = predict(model, x, routes)
    middle = perf_counter()
    safe, adaptive = protect(values, old["risk"], model["calibration"])
    menu, base = old["diverse"], old["order"][:, 10]
    final = prior.rank(adaptive, menu, base)
    end = perf_counter()
    if clock is not None:
        clock.update(base=last_clock["base"]+last_clock["total"], infer=middle-start,
                     guard=end-middle, total=end-start)

    groups = [prior.rank(v, menu, base) for v in (values["flatGain"], values["pooledGain"], values["gain"], safe)]
    groups.append(final)
    scores, order = [torch.cat([old[k][:, [0, 1, 7, 10]], torch.stack(part, 1)], 1)
                     for k, part in zip(("scores", "order"), zip(*groups), strict=True)]
    fields = {k: old[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank",
                                  "top5", "diverse", "risk", "trialRatios", "stress")}
    counts = torch.cat([old["counts"][:, [0, 1, 7, 10]], old["counts"][:, 10:11].expand(-1, 5)], 1)
    return dict(**fields, **values, safe=safe, adaptive=adaptive, scores=scores, order=order,
                counts=counts, choice=order[:, :, 0])
