"""第68课。比较重搜前后、首选与挑战者、放行与否决三组配对结果。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import estimate, learn
import lesson67_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课保护", "只看三条", "旧分重搜", "价值重搜", "首选纠错", "固定保护", "反事实审查")
# 第66课已具备的输入。隔离第67课为对照补算的全池压力和评分。
BASE = ("pool", "counts", "flat", "state", "anchor", "test", "same", "normal", "caps",
        "rank", "top5", "diverse", "fail", "trialRatios", "stress")


def compare(y, first, second):
    """两个互斥事件。相同开场、同一实际限幅下，替换前者会救回或改坏。"""
    n = torch.arange(len(y))
    a, b = y[n, first], y[n, second]
    return torch.stack([~a & b, a & ~b], -1).float()


def local_features(old, lx, local, info):
    signals = torch.stack([info[k] for k in ("keep", "chance", "outside", "dead", "priority")], -1)
    return torch.cat([prior.context(lx, local, old["fail"]), signals,
                      old["rank"].gather(1, old["diverse"])], 1)


def slate(x, mask, scores, info, opened, threshold):
    chance = info["chance"]+opened*info["outside"]
    mix, value = prior.proposed(info, scores, chance)
    yes = chance > threshold
    score, order = prior.rank(mix, mask, yes)
    first = order[:, 0]
    # 将当前范围、路线本身和上课对它的估计一同输入纠错器。
    z = torch.cat([x, torch.stack([scores[k] for k in ("win", "solo", "harm", "risk")]+[value], 2),
                   opened[:, None, None].expand(-1, 9, 1).float()], 2)
    return dict(z=z, mask=mask, score=score, first=first, active=yes, value=value)


def contest(menu):
    # 只挑战实际出手时的第一名。平局在训练时作为“无需改选”样本。
    mask, first, z = menu["mask"], menu["first"], menu["z"]
    i, j = (mask & (torch.arange(mask.size(1)) != first[:, None]) & menu["active"][:, None]).nonzero(as_tuple=True)
    a, b = z[i, first[i]], z[i, j]
    return i, j, torch.cat([a, b[:, 16:]-a[:, 16:]], 1)


def example(visible, old, strict, net):
    settings = net['calibration']
    local, full = prior.masks(old["diverse"], old["valid"])
    lx = prior.features(visible, old, prior.menu_stress(old))
    fx = prior.features(visible, old, old["fullStress"])
    torch.testing.assert_close(lx[local], fx[local], atol=1e-5, rtol=0)
    # 历史训练才会同时生成两份菜单。前三条和全池的排序及机会门槛相同。
    menus = []
    for x, mask, prefix in ((lx, local, "local"), (fx, full, "full")):
        opened = torch.full_like(old["reopen"], prefix == "full")
        scores = prior.assess(net, x, mask)
        menus.append(slate(x, mask, scores, old, opened, settings["chanceCut"]))
    a, b = menus
    assert torch.equal(torch.where(old["reopen"], b["first"], a["first"]), old["choice"][:, 7])
    return dict(x=local_features(old, lx, local, old), normal=strict[:, 0], cap=strict[:, 1],
                **{"a_"+k: v for k, v in a.items()}, **{"b_"+k: v for k, v in b.items()})


def choose_menu(data, opened):
    def select(a, b):
        flag = opened.reshape((-1,)+(1,)*(a.ndim-1))
        return torch.where(flag, b, a)
    return {k[2:]: select(v, data["b_"+k[2:]]) for k, v in data.items() if k.startswith("a_")}


def challenges(data):
    pairs, outcomes = [], []
    cap = data["cap"]
    for opened in (False, True):
        menu = choose_menu(data, torch.full_like(cap[:, 0], opened))
        i, j, x = contest(menu)
        pairs.append(x)
        outcomes.append(compare(cap[i], menu["first"][i], j))
    return torch.cat(pairs), torch.cat(outcomes)


def regression(x, y, cal, check, seed, gpu, hard=False):
    # 加重首选输、挑战者赢的配对和相反配对。校正集始终保持自然频率。
    models = []
    weights = 1+3*y.sum(1) if hard else torch.ones(len(x))
    for offset in range(5):
        g = torch.Generator().manual_seed(seed+offset)
        ids = torch.multinomial(weights, len(x), replacement=True, generator=g)
        models.append(learn(x[ids, None], y[ids, None], cal[:, None], check[:, None], seed+offset, gpu))
    return models


def predict(heads, x):
    return torch.stack([estimate(h, x[:, None])[:, 0] for h in heads]).mean(0)


def correction(model, menu):
    i, j, x = contest(menu)
    gain = torch.zeros_like(menu["score"])
    if len(i):
        win, loss = predict(model["pair"], x).unbind(1)
        gain[i, j] = win-loss
    first = menu["first"]
    high, best = gain.max(1)
    proposal = torch.where(high > model["calibration"]["pairCut"], best, first)
    return gain, proposal


def review_input(menu, pair, proposal, settings):
    n = torch.arange(len(pair))
    j = proposal
    z = menu["z"]
    fixed = menu["value"][n, j]-settings["penalty"]*z[n, j, -3]-settings["fee"]
    fixed = torch.where(j != 0, fixed, 0.)
    x = torch.cat([z[n, j], z[n, j, 16:]-z[:, 0, 16:], pair[n, j, None],
                   fixed[:, None], (j != menu["first"])[:, None].float()], 1)
    return x, fixed


def review_examples(model, data, settings):
    delta = predict(model["search"], data["x"])
    opened = delta[:, 0]-delta[:, 1] > model["calibration"]["searchCut"]
    menu = choose_menu(data, opened)
    gain, proposal = correction(model, menu)
    x, fixed = review_input(menu, gain, proposal, settings)
    keep = torch.zeros_like(proposal)
    label = compare(data["cap"], keep, proposal)
    lost = compare(data["normal"], keep, proposal)[:, 1:]
    y = torch.cat([label, lost], 1)
    active = proposal != 0
    return x[active], y[active], fixed[active], int(data["normal"][:, 0].sum())


def calibrate(pred, y, wins):
    best = None
    for penalty in (0., .125, .25, .5, 1., 2., 4.):
        gain = pred[:, 0]-pred[:, 1]-penalty*pred[:, 2]
        for fee in [i/200 for i in range(41)]+[1.]:
            use = gain > fee
            saved, spoiled, lost = y[use].sum(0).int().tolist()
            if 20*lost > wins:
                continue
            key = saved-spoiled, -lost, -int(use.sum())
            if best is None or key > best:
                best = key
                rule = dict(fee=fee, penalty=penalty, used=-key[2], saved=saved, spoiled=spoiled,
                            lost=lost, wins=wins)
    return rule


@torch.no_grad()
def fit(data, scale, guard, adjust, check, settings, gpu=True):
    def search_outcomes(d):
        return compare(d["cap"], d["a_first"], d["b_first"])

    y = search_outcomes(data)
    x, pairs = challenges(data)
    cx, cy = challenges(scale)
    with closing(Trainer()) if gpu else nullcontext() as card:
        model = dict(search=regression(data["x"], y, scale["x"], search_outcomes(scale), 6800, card),
                     pair=regression(x, pairs, cx, cy, 6810, card, hard=True))
        w, l = predict(model["search"], scale["x"]).unbind(1)
        model["calibration"] = dict(searchCut=float((w-l).quantile(.70)), pairCut=0.)
        gx, gy, fixed, _ = review_examples(model, guard, settings)
        ax, ay, _, _ = review_examples(model, adjust, settings)
        tx, ty, _, wins = review_examples(model, check, settings)
        model["guard"] = regression(gx, gy, ax, ay, 6820, card)
        model["calibration"].update(calibrate(predict(model["guard"], tx), ty, wins))
        model.update(device=card.device if card else "CPU", training=dict(
            n=len(y), search=y.sum(0).int().tolist(), pairs=len(pairs), decisive=pairs.sum(0).int().tolist(),
            guard=len(gy), review=gy.sum(0).int().tolist(), veto=int((fixed <= 0).sum()),
            falseVeto=int(gy[fixed <= 0, 0].sum()), scale=len(cx), adjust=len(ax), check=len(tx)))
    return model


def reviewed(score, proposal, value):
    # 两种保护都只能批准同一提议或退回0号。第二位是被放弃的另一方案。
    active = proposal != 0
    s = score.clone()
    s[active, proposal[active]] = 3.
    s[active, 0] = torch.where(value[active] > 0, 2., 4.)
    return s, s.argsort(dim=1, descending=True, stable=True)


def policy(model, net, visible, old, opened, gpu, clock):
    start = perf_counter()
    cal, settings = model["calibration"], net["calibration"]
    valid = old["counts"][:, 8]
    local, full = prior.masks(old["diverse"], valid)
    lx = prior.features(visible, old, prior.menu_stress(old))
    info = prior.opportunity(net, lx, local, old["fail"])
    win, loss = predict(model["search"], local_features(old, lx, local, info)).unbind(1)
    expand = win-loss > cal["searchCut"]
    before = perf_counter()
    ids = expand.nonzero().flatten()
    stress = lx.new_zeros(len(lx), 9, 8)
    stress[ids] = prior.search(opened, old, ids, gpu)
    after = perf_counter()
    mask = torch.where(expand[:, None], full, local)
    x = torch.where(expand[:, None, None], prior.features(visible, old, stress), lx)
    scores = prior.assess(net, x, mask)
    menu = slate(x, mask, scores, info, expand, settings["chanceCut"])
    gain, proposal = correction(model, menu)
    middle = perf_counter()
    gx, fixed = review_input(menu, gain, proposal, settings)
    active = proposal != 0
    preds = gx.new_zeros(len(gx), 3)
    if active.any():
        preds[active] = predict(model["guard"], gx[active])
    save, spoil, risk = preds.unbind(1)
    value = (save-spoil-cal["penalty"]*risk-cal["fee"])*active
    # 未出手时保留混合排序；出手时首选的比较基准为0。
    corrected = torch.where(active[:, None], gain.masked_fill(~mask, -10.), menu["score"])
    corrected[active, 0] = -2.
    corrected[active, proposal[active]] = 1.5
    final = reviewed(corrected, proposal, value)
    end = perf_counter()
    if clock is not None:
        clock.update(search=after-before, infer=(before-start)+(middle-after), guard=end-middle,
                     layer=end-start, opened=len(ids))
    details = dict(**info, valid=valid, reopen=expand, searchWin=win, searchLoss=loss, searchValue=win-loss,
                   firstPick=menu["first"], pairGain=gain, proposal=proposal, fixedValue=fixed,
                   saveProb=save, spoilProb=spoil, lossRisk=risk, guardValue=value, harm=scores["harm"],
                   risk=scores["risk"])
    return details, stress, menu["score"], corrected, final


@torch.no_grad()
def decide(model, previous, visible, ref, opened, gpu, clock=None):
    net, earlier = previous
    base = {}
    other = prior.decide(net, earlier, visible, ref, opened, gpu, base)
    # 共用第66课及以前的输入，但不得读取第67课重搜的结果。
    old = {k: other[k] for k in BASE}
    d, stress, simple, corrected, final = policy(model, net, visible, old, opened, gpu, clock)
    if clock is not None:
        clock.update(common=base["base"], prior=base["total"], base=base["base"]+base["total"],
                     final=base["base"]+clock["layer"], total=clock["layer"]-base["total"])
    # 正式决策与计时结束，才使用对照组的全池复算和判分。
    local, full = prior.masks(old["diverse"], d["valid"])
    cut = net["calibration"]["chanceCut"]
    menu = prior.rank((other["localWin"]+other["localSolo"])*.5, local, d["chance"] > cut)
    all_menu = prior.rank((other["fullWin"]+other["fullSolo"])*.5, full, d["chance"]+d["outside"] > cut)
    idx = d["reopen"]
    torch.testing.assert_close(stress[idx], other["fullStress"][idx], atol=1e-5, rtol=0)
    fixed = reviewed(corrected, d["proposal"], d["fixedValue"])
    groups = (menu, (other["scores"][:, 7], other["order"][:, 7]),
              (simple, simple.argsort(dim=1, descending=True, stable=True)),
              (corrected, corrected.argsort(dim=1, descending=True, stable=True)), fixed, final)
    scores, order = [torch.cat([other[k][:, [0, 1, 8]], torch.stack(rows, 1)], 1)
                     for k, rows in zip(("scores", "order"), zip(*groups), strict=True)]
    choice = order[:, :, 0]
    left, right = menu[1][:, 0], all_menu[1][:, 0]
    assert torch.equal(choice[:, 4], torch.where(other["reopen"], right, left))
    assert torch.equal(choice[:, 5], torch.where(idx, right, left))
    assert torch.equal(choice[:, 6], d["proposal"])
    extras = {k: other[k] for k in ("localWin", "localSolo", "fullWin", "fullSolo", "fullStress")}
    return dict(**old, **extras, **d, scores=scores, order=order, choice=choice, oldOpen=other["reopen"],
                localPick=left, fullPick=right, priorProposal=choice[:, 4], priorFinal=choice[:, 2])
