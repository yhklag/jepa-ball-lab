"""第69课。先提议，学习放行和重搜对最终执行结果的影响。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
import lesson67_value as base
import lesson68_value as last

POLICIES = ("完整旧计划", "放行即用", "上课审查", "先提议", "单轮学习", "四轮学习", "不重搜", "全重搜", "最终收益")


def offer(prior, x, mask, info, opened):
    net, settings = prior
    scores = base.assess(settings, x, mask)
    # 即使机会估计很低也先从许可集合选一条非零路线。保留第68课纠错器。
    menu = last.slate(x, mask, scores, info, opened, -1.)
    gain, j = last.correction(net, menu)
    assert mask[torch.arange(len(j)), j].all()
    gx, _ = last.review_input(menu, gain, j, settings["calibration"])
    n = torch.arange(len(j))
    # 只取观测、干预前的估值和八轮假想限幅。实际力度只在执行后生成标签。
    trial = x[:, :, -8:]
    u, v = trial[:, 0], trial[n, j]
    signals = torch.stack([info["keep"], info["chance"], info["outside"], info["dead"],
                           scores["win"][n, j], scores["solo"][n, j], scores["harm"][n, j],
                           scores["risk"][n, j], gain[n, j], (j != menu["first"]).float(),
                           u.mean(1), v.mean(1), (v-u).amin(1), (v-u).amax(1), opened.float()], 1)
    features = torch.cat([signals, u, v, x[n, j, -13:-8], x[:, 0, -13:-8]], 1)
    return dict(proposal=j, first=menu["first"], x=features, oldX=gx, order=menu["score"])


def branches(prior, visible, old):
    """双分支仅用于历史训练、分组对照和判卷。"""
    local, full = base.masks(old["diverse"], old["valid"])
    lx = base.features(visible, old, base.menu_stress(old))
    fx = base.features(visible, old, old["fullStress"])
    flags = torch.zeros(len(local), dtype=torch.bool)
    a = offer(prior, lx, local, old, flags)
    b = offer(prior, fx, full, old, ~flags)
    gate = last.local_features(old, lx, local, old)
    return a, b, gate


def matched_labels(routes, result, ids):
    """取同一开场同一轮的标签，另列尚需真实执行的行和路线。"""
    matches = ids[:, :, None] == routes[:, None, :]
    found = matches.any(2)
    pos = matches.int().argmax(2)
    labels = result[torch.arange(len(ids))[:, None], pos].clone()
    # 先清空缺项。调用方须执行所有缺项后才能使用。
    labels[~found] = False
    return labels, ~found


def example(prior, visible, old, strict):
    a, b, gate = branches(prior, visible, old)
    ids = torch.stack([torch.zeros_like(a["proposal"]), a["proposal"], b["proposal"]], 1)
    win, lose = last.predict(prior[0]["search"], gate).unbind(1)
    choose = win-lose > prior[0]["calibration"]["searchCut"]
    return dict(ids=ids, normal=strict[:, 0].gather(1, ids), cap=strict[:, 1].gather(1, ids),
                gate=gate, oldOpen=choose, x=torch.stack([a["x"], b["x"]], 1),
                initial=strict[:, 1].gather(1, torch.stack([a["first"], b["first"]], 1)))


def outcomes(data, repeats=1):
    lab = data["labels"][:, :, :repeats] if "labels" in data else data["cap"].unsqueeze(-1)
    assert lab.size(2) == repeats
    a, b = lab[:, :1], lab[:, 1:]
    normal = data["normal"]
    return torch.stack([(~a & b).float().mean(2), (a & ~b).float().mean(2),
                        (normal[:, :1] & ~normal[:, 1:]).float()], 2)


def net_value(p, cal):
    return p[..., 0]-p[..., 1]-cal["penalty"]*p[..., 2]-cal["fee"]


def common_rule(scores, data):
    # 同一门槛，均须保住至少95%的正常旧胜。先最大化两组总净胜，再减少误伤。
    ix = torch.arange(len(data["cap"])), data["oldOpen"].long()
    y = outcomes(data)[ix].int()
    wins = int(data["normal"][:, 0].sum())
    best = None
    for penalty in (0., .125, .25, .5, 1., 2., 4.):
        for fee in [i/200 for i in range(41)]+[1.]:
            cal = dict(penalty=penalty, fee=fee)
            use = net_value(scores, cal) > 0
            result = (use[:, :, None]*y).sum(1)
            if 20*result[:, 2].max() > wins:
                continue
            saved, spoiled, lost = result.sum(0).tolist()
            key = saved-spoiled, -lost, -int(use.sum())
            if best is None or key > best:
                best = key
                rule = dict(**cal, wins=wins, validation=result.tolist(), used=use.sum(1).tolist())
    return rule


def search_labels(data, model):
    # 每一分支先提议、审查、必要时回退，再比较两个最终行动的真实胜负。
    x = data["x"]
    p = last.predict(model["multi"], x.flatten(0, 1)).reshape(len(x), 2, 3)
    cap = data["cap"]
    final = torch.where(net_value(p, model["calibration"]) > 0, cap[:, 1:], cap[:, :1])

    def paired(played):
        a, b = played.unbind(1)
        return torch.stack([~a & b, a & ~b], 1).float()
    return paired(data["initial"]), paired(final)


@torch.no_grad()
def fit(train, scale, cal, search, tune, gpu=True):
    model = {}
    with closing(Trainer()) if gpu else nullcontext() as card:
        scores = []
        for name, repeats in (("single", 1), ("multi", 4)):
            # 同一开场、同一提议、同一投影和自助抽样。只改变配对标签重复次数。
            model[name] = last.regression(train["x"].flatten(0, 1), outcomes(train, repeats).flatten(0, 1),
                                          scale["x"].flatten(0, 1), outcomes(scale).flatten(0, 1), 6900, card)
            x = cal["x"][torch.arange(len(cal["x"])), cal["oldOpen"].long()]
            scores.append(last.predict(model[name], x))
        rule = model["calibration"] = common_rule(torch.stack(scores), cal)
        targets = search_labels(search, model)
        checks = search_labels(tune, model)
        for name, y, check in zip(("initial", "search"), targets, checks, strict=True):
            model[name] = last.regression(search["gate"], y, tune["gate"], check, 6910, card)
        win, loss = last.predict(model["search"], tune["gate"]).unbind(1)
        rule["searchCut"] = max(0., float((win-loss).quantile(.70)))
        model.update(device=card.device if card else "CPU", training=dict(
            trainN=len(train["x"]), repeats=4, missing=int(train["missing"].sum()),
            searchN=len(search["x"]), tuneN=len(tune["x"]), scaleN=len(scale["x"]), calN=len(cal["x"]),
            initial=targets[0].sum(0).int().tolist(), final=targets[1].sum(0).int().tolist(),
            slopes=[[h["scale"][0] for h in model[k]] for k in ("single", "multi")]))
    return model


def policy(model, prior, visible, old, opened, gpu, clock):
    start = perf_counter()
    cal = model["calibration"]
    valid = old["counts"][:, 8]
    local, full = base.masks(old["diverse"], valid)
    lx = base.features(visible, old, base.menu_stress(old))
    info = base.opportunity(prior[1], lx, local, old["fail"])
    gate = last.local_features(old, lx, local, info)
    win, loss = last.predict(model["search"], gate).unbind(1)
    expand = win-loss > cal["searchCut"]
    before = perf_counter()
    ids = expand.nonzero().flatten()
    stress = lx.new_zeros(len(lx), 9, 8)
    stress[ids] = base.search(opened, old, ids, gpu)
    after = perf_counter()
    mask = torch.where(expand[:, None], full, local)
    x = torch.where(expand[:, None, None], base.features(visible, old, stress), lx)
    menu = offer(prior, x, mask, info, expand)
    middle = perf_counter()
    p = last.predict(model["multi"], menu["x"])
    value = net_value(p, cal)
    final = last.reviewed(menu["order"], menu["proposal"], value)
    end = perf_counter()
    if clock is not None:
        clock.update(search=after-before, infer=(before-start)+(middle-after), guard=end-middle,
                     layer=end-start, opened=len(ids))
    save, spoil, risk = p.unbind(1)
    details = dict(**info, valid=valid, reopen=expand, searchWin=win, searchLoss=loss, searchValue=win-loss,
                   firstPick=menu["first"], proposal=menu["proposal"], saveProb=save, spoilProb=spoil,
                   lossRisk=risk, guardValue=value)
    return details, stress, final


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    net, settings, earlier = previous
    prior = net, settings
    timer = {}
    other = last.decide(net, (settings, earlier), visible, ref, opened, gpu, timer)
    old = {k: other[k] for k in last.BASE}
    d, stress, final = policy(model, prior, visible, old, opened, gpu, clock)
    if clock is not None:
        clock.update(common=timer["common"], prior=timer["layer"], base=timer["final"],
                     final=timer["common"]+clock["layer"], total=clock["layer"]-timer["layer"])
    # 以下只用于对照和复核，不计入部署路径。比较先提议、改训练标签及替换重搜目标。
    a, b, gate = branches(prior, visible, other)
    expand, was = d["reopen"], other["reopen"]
    torch.testing.assert_close(stress[expand], other["fullStress"][expand], atol=1e-5, rtol=0)
    menu = {k: torch.where(was if v.ndim == 1 else was[:, None], b[k], v) for k, v in a.items()}
    old_j = other["proposal"]
    assert torch.equal(menu["proposal"][old_j != 0], old_j[old_j != 0])
    w, l = last.predict(model["initial"], gate).unbind(1)
    cal = model["calibration"]
    original = net_value(last.predict(net["guard"], menu["oldX"]), net["calibration"])
    single = last.predict(model["single"], menu["x"])
    multi = last.predict(model["multi"], menu["x"])
    sv, mv = net_value(single, cal), net_value(multi, cal)

    def review(branch):
        return last.reviewed(branch["order"], branch["proposal"],
                             net_value(last.predict(model["multi"], branch["x"]), cal))

    matched = [last.reviewed(menu["order"], menu["proposal"], v) for v in (original, sv, mv)]
    groups = (*matched, review(a), review(b), final)
    scores, order = [torch.cat([other[k][:, [0, 1, 8]], torch.stack(rows, 1)], 1)
                     for k, rows in zip(("scores", "order"), zip(*groups), strict=True)]
    choice = order[:, :, 0]
    assert torch.equal(choice[:, 8], torch.where(expand, choice[:, 7], choice[:, 6]))
    assert torch.equal(choice[:, 5], torch.where(was, choice[:, 7], choice[:, 6]))
    assert torch.equal(choice[old_j != 0, 3], choice[old_j != 0, 2])
    extras = {k: other[k] for k in ("localWin", "localSolo", "fullWin", "fullSolo", "fullStress")}
    return dict(**old, **extras, **d, scores=scores, order=order, choice=choice, oldOpen=was,
                oldProposal=old_j, oldSearch=other["searchValue"], oldSave=other["saveProb"],
                oldValue=torch.where(old_j != 0, other["guardValue"], -10.), initialValue=w-l,
                localFirst=a["first"], fullFirst=b["first"], priorFirst=menu["first"],
                localProposal=a["proposal"], fullProposal=b["proposal"], priorProposal=menu["proposal"],
                localPick=choice[:, 6], fullPick=choice[:, 7], priorValue=original,
                singleSave=single[:, 0], singleSpoil=single[:, 1], singleValue=sv,
                multiSave=multi[:, 0], multiSpoil=multi[:, 1], multiValue=mv)
