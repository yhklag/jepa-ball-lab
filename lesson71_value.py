"""第71课。由同场执行学习新增覆盖与逐条改道风险，只在可见开场分配预演预算。"""
from contextlib import closing
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import learn
from lesson56_world import matched
import lesson70_value as prior
from lesson70_value import take, predict, rank

POLICIES = ("完整旧计划", "放行即用", "上课保护", "上课未保护", "学习互补",
            "只审首选", "逐条审查", "平均分配", "随机分配", "自主分配")


def legal(valid):
    return torch.arange(9) < valid[:, None]


def coverage_features(x, menu):
    # 名单里表现最好的预演，和指令最接近的那条，可能是两条不同的路线。
    z = torch.cat([x[:, :, 16:19], x[:, :, 23:32], x[:, :, -6:]], 2)
    selected = take(z, menu)
    gap = z[:, :, None]-selected[:, None]
    return torch.cat([x, z-selected.amax(1, keepdim=True), gap.abs().amin(2),
                      gap[..., :3].norm(dim=3).amin(2, keepdim=True),
                      x.new_full((*x.shape[:2], 1), menu.size(1)/4)], 2)


def rescue_features(x):
    return torch.cat([x, x[:, :, 16:]-x[:, :1, 16:], x[:, :1, 16:].expand(-1, x.size(1), -1)], 2)


def examples(data):
    x, pair, valid = data["x"], data["pair"], data["valid"]
    normal, cap = data["normal"], data["cap"]
    triple = cap & normal & data["proof"]
    # 对照同一开场的0号，分开学旧败新胜与旧胜新败。
    labels = []
    for y in (cap, normal, triple):
        labels.extend([y & ~y[:, :1], ~y & y[:, :1]])
    mask = legal(valid)
    mask[:, 0] = False
    risk = rescue_features(x)[mask], torch.stack(labels, 2)[mask].float()

    # 训练时随机补第三条，再问还有谁能救整个名单。未获准的候选不作反例。
    g = torch.Generator().manual_seed(71001)
    third = torch.rand(mask.shape, generator=g).masked_fill(~mask.scatter(1, pair, False), -1.).argmax(1)
    rows, gains = [], []
    for menu in (pair, torch.cat([pair, third[:, None]], 1)):
        available = mask.scatter(1, menu, False)
        extra = cap & ~take(cap, menu).any(1, keepdim=True)
        rows.append(coverage_features(x, menu)[available])
        gains.append(extra[available].float()[:, None])
    return dict(gain=(torch.cat(rows), torch.cat(gains)), risk=risk)


def shortlist(model, x, pair, valid):
    menu, gain = pair, []
    for _ in range(2):
        p = predict(model["gain"], coverage_features(x, menu)).squeeze(2)
        available = legal(valid).scatter(1, menu, False)
        j = p.masked_fill(~available, -1.).argmax(1)
        gain.append(p.masked_fill(~available, 0.))
        menu = torch.cat([menu, j[:, None]], 1)
    return menu, torch.stack(gain, 1)


def risks(model, x, menu):
    y = predict(model["risk"], rescue_features(take(x, menu))).view(len(x), menu.size(1), 3, 2)
    # 同一条件的救回和损失是互斥事件，0号对照自身不产生收益。
    y = y/y.sum(-1, keepdim=True).clamp_min(1.)
    y[:, 0] = 0.
    return y.flatten(2)


def utility(risk, penalty, fee):
    gain, loss, good, harm, joint, broken = risk.unbind(2)
    net = gain-loss+.35*(joint-broken)+.45*good-penalty*harm-fee
    net[:, 0] = 0.
    return net


def calibrate(model, data):
    menu, _ = shortlist(model, data["x"], data["pair"], data["valid"])
    pred = risks(model, data["x"], menu)
    base = data["normal"][:, 0]
    n = torch.arange(len(menu))
    best = None
    for penalty in (.45, .65, .85, 1.05, 1.25):
        for fee in [i/200 for i in range(31)]+[2.]:
            net = utility(pred, penalty, fee)
            pick = rank(menu, net)[1][:, 0]
            normal, cap = data["normal"][n, pick], data["cap"][n, pick]
            lost = int((base & ~normal).sum())
            if lost > .09*int(base.sum()):
                continue
            triple = normal & cap & data["proof"][n, pick]
            quality = (int(2*cap.sum()+normal.sum()+triple.sum()), -lost, -int((pick != 0).sum()))
            if best is None or quality > best:
                best = quality
                rule = dict(penalty=penalty, fee=fee, wins=int(base.sum()), lost=lost,
                            normal=int(normal.sum()), limited=int(cap.sum()), used=-quality[-1])
    return rule


@torch.no_grad()
def fit(train, scale, cal):
    start = perf_counter()
    data, check = examples(train), examples(scale)
    model = {}
    with closing(Trainer()) as card:
        for name, (x, y) in data.items():
            a, b = check[name]
            heads = []
            for seed in range(7100, 7105):
                generator = torch.Generator().manual_seed(seed)
                ix = torch.randint(len(x), (min(len(x), 24000),), generator=generator)
                heads.append(learn(x[ix, None], y[ix, None], a[:, None], b[:, None], seed, card))
            model[name] = heads
        model["device"] = card.device
    model["calibration"] = calibrate(model, cal)
    model["training"] = dict(n=len(train["x"]), scaleN=len(scale["x"]), calN=len(cal["x"]),
                             rows={k: len(v[0]) for k, v in data.items()},
                             positives={k: v[1].sum(0).int().tolist() for k, v in data.items()})
    model["trainSeconds"] = perf_counter()-start
    return model


def schedule(x):
    # 同一可见开场总是用相同的九个压力值。两套随机数分别决定倍率和对照组槽位。
    key = (x[:, 0, [3, 4, 7, 8]]*3200).round().long() @ torch.tensor([1, 3201, 3201**2, 3201**3])
    ratios, slots = [], []
    for seed in key.tolist():
        g = torch.Generator().manual_seed(seed+71000000)
        ratios.append((torch.randperm(9, generator=g)+torch.rand(9, generator=g))/9)
        slots.append(torch.randint(1, 4, (6,), generator=torch.Generator().manual_seed(seed+71100000)))
    return .35+.35*torch.stack(ratios), torch.stack(slots)


def priority(net, risk, count, total, square):
    current = net+.25*total/(count+2)
    other = current[:, None].expand(-1, 4, -1).masked_fill(torch.eye(4, dtype=torch.bool), -torch.inf)
    gap = (current-other.amax(2)).abs()
    gain, loss = risk[:, :, :2].unbind(2)
    uncertainty = (gain+loss-(gain-loss).square()).clamp_min(0).sqrt()
    k = count.clamp_min(1)
    spread = (square/k-(total/k).square()).clamp_min(0).sqrt()
    return ((.05+spread+.25*uncertainty)/((count+1).sqrt()*(.025+gap)))[:, 1:]


def pressure(opened, actions, risk, net, draws, random, mode, gpu):
    """每轮只展开目标备选和0号。只允许过去轮次的反馈影响下一个槽位。"""
    n = torch.arange(len(net))
    total, square = torch.zeros_like(net), torch.zeros_like(net)
    count = torch.zeros_like(net, dtype=torch.long)
    slots, diffs = [], []
    for i, ratio in enumerate(draws.T):
        if i < 3 or mode == 7:
            j = torch.full_like(n, i % 3+1)
        elif mode == 8:
            j = random[:, i-3]
        elif mode == 9:
            j = priority(net, risk, count, total, square).argmax(1)+1
        else:
            raise ValueError("未知分配方式")
        pair = torch.stack([actions[:, 0], actions[n, j]], 1)
        test = torch.stack([ratio, torch.zeros_like(ratio)], 1)
        result = matched(opened, pair, test, gpu)
        delta = result[:, 1]-result[:, 0]
        total[n, j] += delta
        square[n, j] += delta.square()
        count[n, j] += 1
        slots.append(j)
        diffs.append(delta)
    count[:, 0] = len(slots)
    return net+.25*total/(count+2), torch.stack(slots, 1), torch.stack(diffs, 1), count


def propose(model, visible, old):
    x = prior.features(visible, old)
    menu, gain = shortlist(model, x, old["four"][:, :2], old["valid"])
    risk = risks(model, x, menu)
    cal = model["calibration"]
    net = utility(risk, cal["penalty"], cal["fee"])
    draws, random = schedule(x)
    return dict(menu=menu, gain=gain, risk=risk, net=net, draws=draws, random=random)


def review_group(info, pool, opened, mode, gpu):
    menu = info["menu"]
    scores, slots, diff, budget = pressure(opened, take(pool, menu), info["risk"], info["net"],
                                          info["draws"], info["random"], mode, gpu)
    return rank(menu, scores), slots, diff, budget


@torch.no_grad()
def review(model, model70, visible, old, opened, gpu):
    info = propose(model, visible, old)
    menu, net = info["menu"], info["net"]
    x = prior.features(visible, old)
    learned = predict(model70["key"], prior.compare(take(x, menu)))
    full = rank(menu, prior.score(learned))
    champion = full[0][:, 1:].argmax(1)+1
    pair = torch.stack([torch.zeros_like(champion), champion], 1)
    reviewed = rank(menu, net)
    single = rank(pair, take(reviewed[0], pair))
    trials = [review_group(info, old["pool"], opened, i, gpu) for i in (7, 8, 9)]
    pressure_ranks, slots, diff, budget = zip(*trials)
    groups = [full, single, reviewed, *pressure_ranks]
    scores, order = [torch.cat([old[k][:, [0, 1, 8, 7]], torch.stack(rows, 1)], 1)
                     for k, rows in zip(("scores", "order"), zip(*groups), strict=True)]
    counts = torch.cat([old["counts"][:, :2], old["valid"][:, None].expand(-1, 8)], 1)
    keep = {k: old[k] for k in ("pool", "state", "flat", "anchor", "test", "same", "normal",
                                 "caps", "rank", "valid", "oldFour", "four", "key")}
    return dict(**keep, **info, counts=counts, learned=learned, champion=champion, scores=scores,
                order=order, choice=order[:, :, 0], slots=torch.stack(slots, 1),
                diff=torch.stack(diff, 1), budget=torch.stack(budget, 1))
