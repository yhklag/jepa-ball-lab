"""第75课。开场决定是否探测，观察之后才给九条路线评分。"""
from contextlib import closing
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import learn, estimate
from lesson70_value import take, predict
from lesson74_value import score, rank, duels, compare, challenge, utility, WEIGHTS
from lesson44_eval import join

POLICIES = ("完整旧计划", "放行即用", "上课主动", "固定·单源", "主动·单源", "主动·混合",
            "主动·分臂校准", "固定·分臂校准", "按需探索", "按需·普通挑战", "按需·后排强化")
# 定位、区分快慢、有可行路线、选中限幅赢家、正常胜、三关同胜。
COST = (.12, .08, .15, .40, .15, .10)


def gate(model, obs):
    p = predict(model["gate"], obs[:, None])[:, 0].unflatten(1, (2, 6))
    p = p/p.sum(1, keepdim=True).clamp_min(1.)
    net = (p[:, 0]-p[:, 1]) @ obs.new_tensor(COST)
    different = (obs[:, 6:8] != obs[:, 8:10]).any(1)
    arm = different & (net > model["threshold"])
    return arm.long(), net, p


def calibrated(model, x, arm):
    # 两个校准表作用于同一混合网络。只查询已经选择的首推。
    scale, offset = [x.new_tensor(model[k])[arm, None] for k in ("scale", "offset")]
    p = (predict(model["mixed"], x)*scale+offset).clamp(0, 1)
    p[..., 2] = torch.minimum(p[..., 2], p[..., :2].amin(2))
    return p, utility(p)


def values(model, previous, x, arm, g):
    if g == 2:
        return score(previous, x)
    if g <= 5:
        return score({"value": model["mixed" if g == 5 else "fixed"]}, x)
    return calibrated(model, x, arm)


def duel(model, previous, x, order, g):
    if g == 2:
        head = previous
    elif g in (9, 10):
        head = model["hard" if g == 10 else "plain"]
    else:
        return order, None, None, None
    p, net = compare(head, x, order)
    margin = head["margin"]
    return challenge(order, net, margin), p, net, margin


def decide(model, previous, obs, x, simple):
    arm, net, prob = gate(model, obs)
    arm = torch.stack([torch.zeros_like(arm), torch.zeros_like(arm), torch.ones_like(arm),
                       torch.zeros_like(arm), torch.ones_like(arm), torch.ones_like(arm),
                       torch.ones_like(arm), torch.zeros_like(arm), arm, arm, arm], 1)
    orders = list(simple.unbind(1))
    details = [None, None]
    rows = torch.arange(len(x))
    for g in range(2, len(POLICIES)):
        a = arm[:, g]
        z = x[rows, a]
        p, v = values(model, previous, z, a, g)
        before = rank(v, z)
        order, chance, advantage, margin = duel(model, previous, z, before, g)
        orders.append(order)
        details.append(dict(p=p, score=v, before=before, chance=chance, net=advantage, margin=margin))
    order = torch.stack(orders, 1)
    return dict(arm=arm, order=order, choice=order[:, :, 0], gateNet=net, gateProb=prob,
                previousTop=details[2]["before"][:, 0], plainNet=details[9]["net"], hardNet=details[10]["net"]), details


def gate_labels(block, order):
    y = block["y"]
    row = torch.arange(len(y))[:, None], torch.arange(2), order[:, :, 0]
    events = torch.cat([block["evidence"], y[..., 0].bool().any(2, keepdim=True), y[row].bool()], 2)
    a, b = events.unbind(1)
    return torch.cat([b & ~a, a & ~b], 1).float()[:, None]


def pairs(block, order):
    x = block["x"].flatten(0, 1)
    y = block["y"].flatten(0, 1)
    return duels(x, order.flatten(0, 1), y)


def ensemble(x, y, a, b, seed, card, weights=None):
    # 两个对照均有放回地抽取相同条数，后排强化只改变训练抽样概率。
    n = x.shape[0]*x.shape[1]
    mass = torch.ones(n) if weights is None else weights.flatten()
    heads = []
    for offset in range(5):
        gen = torch.Generator().manual_seed(seed+offset)
        ids = torch.multinomial(mass, n, replacement=True, generator=gen)
        z, t = [v.flatten(0, 1)[ids][:, None] for v in (x, y)]
        heads.append(learn(z, t, a, b, seed+offset, card))
    return heads


def recalibrate(model, x, y, arm):
    raw = predict(model["mixed"], x).double()
    for side in (0, 1):
        p = raw[arm == side]
        t = y[arm == side].double()
        z = p-p.mean((0, 1))
        slope = ((z*t).sum((0, 1))/z.square().sum((0, 1)).clamp_min(1e-8)).clamp_min(0)
        model["scale"].append(slope.tolist())
        model["offset"].append((t.mean((0, 1))-slope*p.mean((0, 1))).tolist())


def mixed(block, seed):
    n = len(block["x"])
    arm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) % 2
    return block["x"][torch.arange(n), arm], block["y"][torch.arange(n), arm], arm


def ordering(model, b):
    x = b["x"].flatten(0, 1)
    arm = torch.arange(len(x)) % 2
    return rank(calibrated(model, x, arm)[1], x).view(-1, 2, 9)


def threshold(net, delta):
    # 事先列出候选门槛。只用第72课的实际增益选，净胜相同时优先少变更。
    candidates = [i/400 for i in range(25)]+[1.]
    def key(m):
        selected = net > m
        return round(float(delta[selected].sum()), 5), -int(selected.sum())
    best = max(candidates, key=key)
    gain, count = key(best)
    return best, dict(gain=gain, changes=-count, n=len(delta))


@torch.no_grad()
def fit(samples):
    start = perf_counter()

    def block(lo, hi):
        return join([v for s, v in sorted(samples.items()) if lo <= s//1000 <= hi])

    tr, cal, later, scale, check = [block(lo, hi) for lo, hi in ((61, 66), (67, 67), (68, 70), (71, 71), (72, 72))]
    with closing(Trainer()) as card:
        model = dict(device=card.device, scale=[], offset=[], threshold=0., trainSeeds=sorted(samples))
        model["fixed"] = ensemble(tr["x"][:, 0], tr["y"][:, 0], cal["x"][:, 0], cal["y"][:, 0], 7500, card)
        x, y, _ = mixed(tr, 7501)
        z, t, arm = mixed(cal, 7502)
        model["mixed"] = ensemble(x, y, z, t, 7500, card)
        recalibrate(model, z, t, arm)
        orders, valid, hold = [ordering(model, b) for b in (later, scale, check)]
        model["gate"] = ensemble(later["obs"][:, None], gate_labels(later, orders),
                                 scale["obs"][:, None], gate_labels(scale, valid), 7510, card)
        x, y = pairs(later, orders)
        z, t = pairs(scale, valid)
        deep = y[..., 0].bool() & (torch.arange(8) >= 1)
        # 榜首输且全池仅一条能过限幅时，额外提高这位后排赢家的抽样权重。
        unique = deep & (y[..., 0].sum(1, keepdim=True) == 1)
        mass = 1.+3*deep.float()+4*unique.float()
        for name, w in (("plain", None), ("hard", mass)):
            model[name] = dict(challenge=ensemble(x, y, z, t, 7520, card, w))

    _, net, _ = gate(model, check["obs"])
    change = gate_labels(check, hold)[:, 0].view(-1, 2, 6)
    delta = (change[:, 0]-change[:, 1]) @ net.new_tensor(COST)
    # 两条指令相同就没有改选机会，确定门槛时也遵守线上这一条件。
    obs = check["obs"]
    same = (obs[:, 6:8] == obs[:, 8:10]).all(1)
    model["threshold"], model["selection"] = threshold(net.masked_fill(same, -1.), delta)
    use = gate(model, check["obs"])[0]
    row = torch.arange(len(use)), use
    for name in ("plain", "hard"):
        head = model[name]
        _, scores = compare(head, check["x"][row], hold[row])
        gain, j = scores.max(1)
        actual = utility(take(check["y"][row], hold[row]))
        diff = actual[torch.arange(len(j)), j+1]-actual[:, 0]
        head["margin"], head["selection"] = threshold(gain, diff)
    model["training"] = dict(openings=len(tr["x"]), candidates=len(tr["x"])*9,
                             gate=len(later["x"]), pairs=len(y)*8, rear=int(deep.sum()), unique=int(unique.sum()),
                             calibration=len(cal["x"]), scale=len(scale["x"]), selection=len(check["x"]))
    model["trainSeconds"] = perf_counter()-start
    return model
