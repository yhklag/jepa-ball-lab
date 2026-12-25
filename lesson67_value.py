"""第67课。先判断救援机会在哪里，再决定是否重搜，并学习单一赢家。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
from lesson61_value import pressure
import lesson66_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课动态", "失败预警", "机会识别", "始终重搜", "按需重搜", "唯一赢家", "保护决策")


def masks(menu, valid):
    ids = torch.arange(9)
    local = (menu[:, :, None] == ids).any(1)
    full = (ids > 0) & (ids < valid[:, None])
    assert (local.sum(1) == 3).all() and not (local & ~full).any()
    return local, full


def events(cap, local, full):
    keep = cap[:, 0]
    inside = (cap & local).any(1)
    any_win = (cap & full).any(1)
    return torch.stack([keep, ~keep & inside, ~keep & ~inside & any_win, ~keep & ~any_win], 1)


def menu_stress(old):
    # 上课六个槽位为0号和前五名，0号可能重复出现。只使用原名单及0号的压力测试。
    cols = old["top5"][:, :, None].expand(-1, -1, 8)
    out = old["stress"].new_zeros(len(cols), 9, 8)
    out.scatter_(1, cols, old["stress"][:, 1:])
    out[:, 0] = old["stress"][:, 0]
    return out


def features(visible, old, stress):
    idx = old["trialRatios"].argsort(1)
    tests = stress.gather(2, idx[:, None].expand_as(stress))
    return torch.cat([visible["x"], old["normal"][..., None], old["same"][..., None],
                      old["caps"], old["rank"][..., None], tests], 2)


def context(x, mask, fail):
    # 仅用当前名单的统计量，避免将重搜结果提前输入首轮判断。
    avg = (x*mask[..., None]).sum(1)/mask.sum(1, keepdim=True)
    best = x.masked_fill(~mask[..., None], -torch.inf).amax(1)
    return torch.cat([x[:, 0], avg[:, 16:], best[:, -13:], fail[:, None]], 1)


def paired(x, mask):
    average = (x*mask[..., None]).sum(1)/mask.sum(1, keepdim=True)
    return torch.cat([x, x[..., 16:]-x[:, :1, 16:], x[..., -13:]-average[:, None, -13:],
                      mask.sum(1)[:, None, None].expand(-1, 9, 1).float()], 2)


def example(visible, old, stress, strict):
    valid = old["counts"][:, 8]
    local, full = masks(old["diverse"], valid)
    x = features(visible, old, stress)
    local_x = features(visible, old, menu_stress(old))
    torch.testing.assert_close(x[local], local_x[local], atol=1e-5, rtol=0)
    normal, cap = strict[:, :2].unbind(1)
    return dict(x=x, localX=local_x, local=local, full=full, fail=old["fail"], cap=cap, normal=normal)


def samples(data, rows):
    x, lx, local, full, fail, cap, normal = [data[k][rows] for k in
                                          ("x", "localX", "local", "full", "fail", "cap", "normal")]
    result = dict(event=(context(lx, local, fail)[:, None], events(cap, local, full)[:, None].float()))
    # 同一开场有原名单、全池两种任务。一个赢家的定义随允许集合改变。
    mask = torch.cat([local, full])
    y = cap.repeat(2, 1)
    n = (y & mask).sum(1)
    pairs = torch.cat([paired(lx, local), paired(x, full)])
    for key, use, target in (
        ("win", mask & ~y[:, :1] & (n > 0)[:, None], y),
        ("solo", mask & ~y[:, :1] & (n == 1)[:, None], y),
        ("harm", mask & y[:, :1], ~y),
        ("risk", mask, (normal[:, :1] & ~normal).repeat(2, 1)),
    ):
        result[key] = pairs[use][:, None], target[use][:, None, None].float()
    return result


@torch.no_grad()
def fit(train, scale, gpu=True):
    rows = torch.arange(len(train["x"]))
    target = samples(train, rows)
    check = samples(scale, torch.arange(len(scale["x"])))
    info = {k: dict(n=len(x), positive=y.sum((0, 1)).int().tolist()) for k, (x, y) in target.items()}
    models = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        for seed in range(670, 675):
            g = torch.Generator().manual_seed(67000+seed)
            boot = samples(train, torch.randint(len(rows), (len(rows),), generator=g))
            models.append({k: learn(*p, *check[k], seed, card) for k, p in boot.items()})
        device = card.device if card else "CPU"
    return dict(heads=models, device=device, training=info, baseChance=float(target["event"][1][:, 0, 1].mean()))


def predict(model, key, x):
    return torch.stack([estimate(h[key], x) for h in model["heads"]]).mean(0)


def opportunity(model, x, local, fail):
    p = predict(model, "event", context(x, local, fail)[:, None])[:, 0]
    total = p.sum(1, keepdim=True)
    p = torch.where(total > 0, p/total.clamp_min(1e-12), .25)
    keep, chance, outside, dead = p.unbind(1)
    return dict(keep=keep, chance=chance, outside=outside, dead=dead, priority=outside*(1-chance))


def assess(model, x, mask):
    z = paired(x, mask)[mask][:, None]
    out = {}
    for k in ("win", "solo", "harm", "risk"):
        score = x.new_zeros(mask.shape)
        score[mask] = predict(model, k, z).flatten()
        out[k] = score
    return out


def gate(info, cal):
    expand = info["priority"] > cal["openCut"]
    chance = info["chance"]+expand*info["outside"]
    return expand, chance, chance > cal["chanceCut"]


def proposed(info, scores, chance):
    blend = (scores["win"]+scores["solo"])*.5
    gain = chance[:, None]*blend-info["keep"][:, None]*scores["harm"]
    return blend, gain


def calibrate(model, data):
    """校准分位数决定风险、机会及重搜门槛。保护组另外限制正常旧胜损失。"""
    local, full, fail, normal, cap = [data[k] for k in ("local", "full", "fail", "normal", "cap")]
    info = opportunity(model, data["localX"], local, fail)
    cal = dict(riskCut=float(fail.quantile(.75)), chanceCut=float(info["chance"].quantile(.75)),
               openCut=float(info["priority"].quantile(.70)))
    expand, chance, yes = gate(info, cal)
    mask = torch.where(expand[:, None], full, local)
    x = torch.where(expand[:, None, None], data["x"], data["localX"])
    scores = assess(model, x, mask)
    _, gain = proposed(info, scores, chance)
    wins = int(normal[:, 0].sum())
    n = torch.arange(len(mask))
    best = None
    for penalty in (0., .125, .25, .5, 1., 2., 4.):
        val = gain-penalty*scores["risk"]
        high, pos = val.masked_fill(~mask, -torch.inf).max(1)
        for fee in [i/200 for i in range(41)]+[1.]:
            j = torch.where(yes & (high > fee), pos, 0)
            loss = int((normal[:, 0] & ~normal[n, j]).sum())
            if 20*loss > wins:
                continue
            net = int(cap[n, j].sum()-cap[:, 0].sum())
            key = net, -loss, -int((j != 0).sum())
            if best is None or key > best:
                best = key
                rule = dict(**cal, n=len(n), penalty=penalty, fee=fee, used=-key[2], wins=wins,
                            net=net, lost=loss, opened=int(expand.sum()))
    return rule


def search(opened, old, idx, gpu):
    """只重算指定现场。重搜时对获准路线使用和原名单相同的八轮限幅。"""
    if not len(idx):
        return old["stress"].new_empty(0, 9, 8)
    # 截取 matched 所用的第16帧观测与历史轨迹，不传入后续结局。
    scene = list(opened)
    for k in (2, 3, 4, -1):
        scene[k] = opened[k][idx]
    scene[6] = [{k: opened[6][-1][k][idx] for k in ("prob", "weights", "x", "located")}]
    scene[8] = [part[idx] for part in opened[8]]
    mask = torch.arange(9) < old["counts"][idx, 8:9]
    pool = old["pool"][idx]
    allowed = torch.where(mask[:, :, None], pool, pool[:, :1])
    return pressure(scene, allowed, old["trialRatios"][idx], gpu).masked_fill(~mask[:, :, None], 0.)


def rank(v, mask, attempt, guarded=False):
    # 未过机会门槛把0号置顶。禁用或未入围路线必须排在当前可选项之后。
    scores = v.masked_fill(~mask, -10.)
    scores[:, 0] = torch.where(attempt, 0. if guarded else -1., 2.)
    return scores, scores.argsort(dim=1, descending=True, stable=True)


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    base_clock = {}
    old = prior.decide(previous[1], previous[0], visible, ref, opened, gpu, base_clock)
    start = perf_counter()
    cal = model["calibration"]
    valid = old["counts"][:, 8]
    local, full = masks(old["diverse"], valid)
    lx = features(visible, old, menu_stress(old))
    info = opportunity(model, lx, local, old["fail"])
    expand, chance, yes = gate(info, cal)
    first = perf_counter()
    full_stress = lx.new_zeros(len(lx), 9, 8)
    idx = expand.nonzero().flatten()
    full_stress[idx] = search(opened, old, idx, gpu)
    again = perf_counter()
    fx = features(visible, old, full_stress)
    mask = torch.where(expand[:, None], full, local)
    used = assess(model, torch.where(expand[:, None, None], fx, lx), mask)
    blend, gain = proposed(info, used, chance)
    middle = perf_counter()
    value = gain-cal["penalty"]*used["risk"]-cal["fee"]
    value = value.masked_fill(~mask, 0.)
    final = rank(value, mask, yes, guarded=True)
    end = perf_counter()
    if clock is not None:
        clock.update(base=base_clock["base"]+base_clock["total"],
                     infer=first-start+middle-again, search=again-first,
                     guard=end-middle, total=end-start)

    # 冻结以上决定以后，才补跑未重搜场景，供始终重搜组和回放使用。
    other = (~expand).nonzero().flatten()
    full_stress[other] = search(opened, old, other, gpu)
    fx = features(visible, old, full_stress)
    a, b = assess(model, lx, local), assess(model, fx, full)
    general = used["win"]
    groups = [rank(a["win"], local, old["fail"] > cal["riskCut"]),
              rank(a["win"], local, info["chance"] > cal["chanceCut"]),
              rank(b["win"], full, info["chance"]+info["outside"] > cal["chanceCut"]),
              rank(general, mask, yes), rank(blend, mask, yes), final]
    scores, order = [torch.cat([old[k][:, [0, 1, 8]], torch.stack(part, 1)], 1)
                     for k, part in zip(("scores", "order"), zip(*groups), strict=True)]
    counts = torch.cat([old["counts"][:, :2], valid[:, None].expand(-1, 7)], 1)
    fields = {k: old[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal", "caps", "rank",
                                  "top5", "diverse", "fail", "trialRatios", "stress")}
    return dict(**fields, **info, valid=valid, reopen=expand, fullStress=full_stress,
                localWin=a["win"], localSolo=a["solo"], fullWin=b["win"], fullSolo=b["solo"],
                harm=used["harm"], risk=used["risk"], value=value, scores=scores,
                counts=counts, order=order, choice=order[:, :, 0])
