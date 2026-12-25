"""第72课。在同一份四条名单里学错选代价、两两胜负和有界的追加预演。"""
from contextlib import closing
from time import perf_counter

import torch

from lesson51_world import chunk, observed, unique
import lesson52_plan as plan
from lesson52_net import Trainer
from lesson55_value import learn
import lesson70_value as prior70
from lesson70_value import predict, rank, take
import lesson71_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课自主", "上课无复核", "后悔估计",
            "加入两两对决", "固定假设算满", "固定假设早停", "按需换板算满", "按需换板早停")
WEIGHTS = (.60, .25, .15)
STEP = .04


def labels(y):
    """[开场,路线,条件]。同胜同败没有方向，四条全败也没有可避免的后悔。"""
    missed = y.any(1, keepdim=True) & ~y
    won = y[:, :, None] & ~y[:, None]
    return missed.float(), won.float()


def pairs(x):
    z = x[:, :, 16:]
    left = x[:, :, None].expand(-1, -1, 4, -1)
    right = z[:, None].expand(-1, 4, -1, -1)
    return torch.cat([left, right, z[:, :, None]-right], -1)


def examples(model71, data):
    x = data["x"]
    menu, _ = prior.shortlist(model71, x, data["pair"], data["valid"])
    a = take(x, menu)
    cap, normal, proof = [take(data[k], menu) for k in ("cap", "normal", "proof")]
    y = torch.stack([cap, normal, cap & normal & proof], 2)
    regret, duel = labels(y)
    other = ~torch.eye(4, dtype=torch.bool)
    return dict(regret=(prior70.compare(a), regret), duel=(pairs(a)[:, other], duel[:, other])), y


def estimates(model, x, compare=True):
    regret = predict(model["regret"], prior70.compare(x))
    if not compare:
        return regret, None
    p = predict(model["duel"], pairs(x).flatten(1, 2)).unflatten(1, (4, 4))
    p[:, range(4), range(4)] = 0
    # 行独胜与列独胜互斥。余下的质量对应同胜或同败。
    return regret, p/(p+p.transpose(1, 2)).clamp_min(1.)


def utility(regret, duel=None):
    weights = regret.new_tensor(WEIGHTS)
    raw = -regret
    if duel is not None:
        raw = .5*(raw+(duel-duel.transpose(1, 2)).sum(2)/3)
    return (raw*weights).sum(-1)


def protect(score, fee):
    result = score.clone()
    result[:, 0] += fee
    return result


def calibrate(menu, score, target):
    n = torch.arange(len(menu))
    old = target[:, 0, 1]
    best = None
    for fee in [k/400 for k in range(101)]+[2.]:
        picked = rank(menu, protect(score, fee))[1][:, 0]
        slot = (menu == picked[:, None]).long().argmax(1)
        cap, clean, joint = target[n, slot].unbind(1)
        lost = int((old & ~clean).sum())
        if lost > .09*int(old.sum()):
            continue
        key = (int(12*cap.sum()+5*clean.sum()+3*joint.sum()), -lost, -int((picked != 0).sum()))
        if best is None or key > best:
            best = key
            rule = dict(fee=fee, wins=int(old.sum()), lost=lost, normal=int(clean.sum()),
                        limited=int(cap.sum()), joint=int(joint.sum()), used=-key[-1])
    return rule


@torch.no_grad()
def fit(model71, train, scale, cal):
    start = perf_counter()
    data, _ = examples(model71, train)
    check, _ = examples(model71, scale)
    model = {}
    with closing(Trainer()) as card:
        for name, (x, y) in data.items():
            a, b = check[name]
            heads = []
            for seed in range(7200, 7205):
                g = torch.Generator().manual_seed(seed)
                ix = torch.randint(len(x), (len(x),), generator=g)
                heads.append(learn(x[ix], y[ix], a, b, seed, card))
            model[name] = heads
        model["device"] = card.device
    menu, _ = prior.shortlist(model71, cal["x"], cal["pair"], cal["valid"])
    regret, duel = estimates(model, take(cal["x"], menu))
    _, target = examples(model71, cal)
    model["calibration"] = dict(solo=calibrate(menu, utility(regret), target),
                                pair=calibrate(menu, utility(regret, duel), target))
    model["training"] = dict(n=len(train["x"]), scaleN=len(scale["x"]), calN=len(cal["x"]),
                             rows={k: len(x)*x.size(1) for k, (x, y) in data.items()},
                             positives={k: y.sum((0, 1)).int().tolist() for k, (x, y) in data.items()})
    model["trainSeconds"] = perf_counter()-start
    return model


def panel_scores(fields, trace, rows, actions, level, panel, gpu):
    """每个现场按同一限幅、同一组后验墙、同一末推规则比较四条。"""
    output = []
    for ix in rows.split(12):
        p, v, goal, state, hit = chunk(fields, ix)
        # 两个半区各有18个分位点。每轮各取6个，不改变停顿与混合样本的配比。
        bank = plan.hypotheses(state, trace[ix], len(ix), 18)
        col = 3*torch.arange(12)+panel[ix, None]
        boards = take(bank, col)
        dist = torch.stack([(trace[ix, -1, :2]-goal).square().sum(-1),
                            (p-goal).square().sum(-1)], 1)
        cmd = actions[ix]
        table = plan.rollout(p, v, goal, boards, cmd[:, :, :2]*level[ix, None, None],
                             cmd[:, :, 2].long(), dist, gpu)
        output.append(plan.terminal(table, state, hit).clamp(0., 1.))
    return torch.cat(output)


def gap(score):
    a, b = score.topk(2).values.unbind(1)
    return a-b


def certain(margin, remaining):
    # 一轮至多让一对分差变化 STEP。等号处仍可能触发并列裁决。
    return margin > STEP*remaining+1.e-6


def needs_fresh(result, score):
    peak = result.amax(1)
    best = result.gather(1, score.argmax(1, keepdim=True)).squeeze(1)
    return (peak-result.amin(1) < .05) | (best < peak-1.e-6)


def stress(opened, menu, actions, levels, start, group, gpu):
    if group not in (6, 7, 8, 9):
        raise ValueError("未知复核策略")
    reps, inv, trace = unique(opened)
    fields = observed(opened)
    assert torch.equal(actions, actions[reps][inv]) and torch.equal(levels, levels[reps][inv])
    torch.testing.assert_close(start, start[reps][inv], rtol=0, atol=1.e-6)
    scores = start[reps].clone()
    panels = torch.full((len(reps), 3), -1, dtype=torch.long)
    evidence = scores.new_zeros(len(reps), 3, 4)
    lead = gap(scores)[:, None].repeat(1, 4)
    current = torch.zeros(len(reps), dtype=torch.long)
    active = torch.arange(len(reps))
    for i in range(3):
        if group in (7, 9):
            active = active[~certain(lead[active, i], 3-i)]
        if not len(active):
            break
        panel = torch.zeros(len(trace), dtype=torch.long)
        panel[reps[active]] = current[active]
        result = panel_scores(fields, trace, reps[active], actions, levels[:, i], panel, gpu)
        panels[active, i] = current[active]
        evidence[active, i] = result
        scores[active] += STEP*result
        lead[active, i+1:] = gap(scores[active])[:, None]
        if group in (8, 9) and i < 2:
            current[active] += needs_fresh(result, scores[active]).long()
    return rank(menu, scores[inv]), panels[inv], evidence[inv], lead[inv]


def decision(model, x, menu, compare=True):
    regret, duel = estimates(model, take(x, menu), compare)
    fee = model["calibration"]["pair" if compare else "solo"]["fee"]
    return protect(utility(regret, duel), fee), regret, duel


@torch.no_grad()
def review(model, visible, old, opened, gpu):
    x = prior70.features(visible, old)
    menu = old["menu"]
    start, regret, duel = decision(model, x, menu)
    solo = protect(utility(regret), model["calibration"]["solo"]["fee"])
    levels = old["draws"][:, :3]
    actions = take(old["pool"], menu)
    runs = [stress(opened, menu, actions, levels, start, i, gpu) for i in (6, 7, 8, 9)]
    ranks, panels, evidence, lead = zip(*runs)
    groups = [rank(menu, solo), rank(menu, start), *ranks]
    scores, order = [torch.cat([old[k][:, [0, 1, 9, 6]], torch.stack(rows, 1)], 1)
                     for k, rows in zip(("scores", "order"), zip(*groups), strict=True)]
    choice = order[:, :, 0]
    assert torch.equal(choice[:, 6::2], choice[:, 7::2])
    keep = {k: old[k] for k in ("pool", "state", "counts", "flat", "anchor", "test", "same",
                                 "normal", "caps", "rank", "valid", "menu", "gain", "risk")}
    return dict(**keep, regret=regret, duel=duel, start=start, scores=scores, order=order, choice=choice,
                levels=levels, panels=torch.stack(panels, 1), evidence=torch.stack(evidence, 1),
                lead=torch.stack(lead, 1))
