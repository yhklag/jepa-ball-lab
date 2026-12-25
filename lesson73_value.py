"""第73课。先封存挡板样本，再检验预测。扩池不删除入围路线，最终只审查前两名。"""
from contextlib import closing
from time import perf_counter

import torch

from lesson40_world import move
from lesson41_sense import infer
from lesson43_plan import history_events
from lesson51_world import chunk, observed, unique
import lesson52_plan as plan
from lesson52_net import Trainer
from lesson55_value import learn
from lesson70_value import features, predict, take
from lesson71_value import legal, schedule, shortlist
import lesson72_value as prior

POLICIES = ("完整旧计划", "放行即用", "上课自主", "固定样本", "等权假设",
            "观测加权", "随机扩池", "全量扩池", "自主扩池", "头两名纠错")
WEIGHTS = prior.WEIGHTS
VISION = ("observed", "predicted", "walls", "errors", "weight", "check")


def anticipate(trace):
    # 第4帧末位置与速度来自相机读数。首推已发生，后面12帧没有动作。
    prefix = trace[:, :4]
    walls = plan.hypotheses(infer(prefix, True), prefix, len(prefix), 18)[..., :7]
    p, v = trace[:, 4:5, :2], trace[:, 4:5, 2:4]
    path, _, _ = move(p, v, walls, 4, 12, torch.zeros_like(p), torch.zeros_like(p[..., 0]))
    return walls, path[..., 0]


def validate(trace):
    walls, predicted = anticipate(trace)
    target = trace[:, :, 4]
    errors = (predicted[:, :, :8]-target[:, None, 4:12]).abs().mean(2)
    # 前半组负责停顿核验，后半组负责混合场地进球，不改变两个任务的总权重。
    weight = .5*(-errors.view(-1, 2, 18)/.35).softmax(2).flatten(1)
    future = predicted[:, :, 8:]
    estimate = torch.stack([future.mean(1), (future*weight[..., None]).sum(1)], 1)
    check = (estimate-target[:, None, 12:]).abs().mean(2)
    return dict(observed=target, predicted=predicted, walls=walls, errors=errors, weight=weight, check=check)


def terminal(table, state, reached, weight):
    # 与第52课相同的末推反馈分组，先按假设可信度累计，再为每种可见反馈选择末推。
    dist, bits, reject, _, _ = table.unbind(-1)
    m = dist.size(-1)//2
    plausible = (state["prob"][:, 4]/.13).clamp_max(1)[:, None, None, None]
    proof = reject[..., :m]*((bits[..., :m] > 0) | state["located"][:, None, None, None])
    hits = (dist[..., m:] <= 3.) | reached[:, None, None, None]
    reward = torch.cat([.85*plausible*proof, .15*hits], -1)
    return plan.feedback(2*weight[:, None, None]*reward, bits)


def simulate(fields, trace, vision, rows, commands, levels, gpu, modes):
    """只为 rows 指定的现场和候选推演。三种比较使用相同的三档模拟限幅。"""
    output = []
    index = torch.arange(0, 36, 3) if modes == (0,) else torch.arange(36)
    for local in torch.arange(len(rows)).split(12):
        ix = rows[local]
        p, v, g, z, hit = chunk(fields, ix)
        boards = history_events(trace[ix], vision["walls"][ix][:, index])
        dist = torch.stack([(trace[ix, -1, :2]-g).square().sum(-1), (p-g).square().sum(-1)], 1)
        cmd = commands[local]
        a = (cmd[:, :, None, :2]*levels[ix, None, :, None]).flatten(1, 2)
        t = cmd[:, :, 2].long().repeat_interleave(3, 1)
        table = plan.rollout(p, v, g, boards, a, t, dist, gpu)
        result = []
        for mode in modes:
            if mode == 2:
                value = terminal(table, z, hit, vision["weight"][ix])
            else:
                source = table[..., ::3, :] if mode == 0 and len(index) == 36 else table
                value = plan.terminal(source, z, hit)
            result.append(value.reshape(len(ix), -1, 3).mean(2))
        output.append(torch.stack(result, 1))
    return torch.cat(output)


def outside(menu, valid):
    return legal(valid).scatter(1, menu, False)


def invite(model72, x, menu, initial, ids):
    # 每位挑战者和名单中的前三个固定参照一起打分。按参照均分对齐，原四条分数不动。
    common = menu[:, None, :3].expand(-1, ids.size(1), -1)
    options = torch.cat([common, ids[..., None]], 2)
    context = x[:, None].expand(-1, ids.size(1), -1, -1).flatten(0, 1)
    rating = prior.decision(model72, context, options.flatten(0, 1))[0].view(len(ids), -1, 4)
    return rating[:, :, 3]-rating[:, :, :3].mean(2)+initial[:, :3].mean(1, keepdim=True)


def prepare(model72, x, pool, menu, valid, opened, gpu, modes=(2,)):
    _, _, trace = unique(opened)
    fields = observed(opened)
    vision = validate(trace)
    levels = schedule(x)[0][:, :3]
    initial = prior.decision(model72, x, menu)[0]
    preview = simulate(fields, trace, vision, torch.arange(len(x)), take(pool, menu), levels, gpu, modes)
    forecast = x.new_full((len(x), 3, 9), -1.)
    for k, mode in enumerate(modes):
        forecast[:, mode].scatter_(1, menu, preview[:, k])
    base = x.new_full((len(x), 9), -10.).scatter_(1, menu, initial)
    return dict(x=x, pool=pool, menu=menu, valid=valid, base=base, forecast=forecast, levels=levels,
                **vision), (fields, trace)


def expand(model72, info, scene, use, gpu):
    mask = outside(info["menu"], info["valid"])
    fields, trace = scene
    for count in (4, 5):
        rows = torch.where(use & (mask.sum(1) == count))[0]
        if not len(rows):
            continue
        ids = mask[rows].nonzero()[:, 1].view(-1, count)
        menu = info["menu"][rows]
        initial = take(info["base"][rows], menu)
        base = invite(model72, info["x"][rows], menu, initial, ids)
        cmd = take(info["pool"][rows], ids)
        preview = simulate(fields, trace, info, rows, cmd, info["levels"], gpu, (2,))
        info["base"][rows[:, None], ids] = base
        info["forecast"][rows[:, None], 2, ids] = preview[:, 0]


def scores(info, use, mode=2, bonus=0.):
    included = torch.zeros_like(info["base"], dtype=torch.bool).scatter_(1, info["menu"], True)
    included |= legal(info["valid"]) & use[:, None]
    forecast = info["forecast"][:, mode]
    assert (forecast[included] >= 0).all()
    score = info["base"]+.12*forecast
    score[:, 0] += bonus
    return score.masked_fill(~included, -10.)


def ordered(score):
    return score.argsort(dim=-1, descending=True, stable=True)


def context(info):
    weights = info["weight"]
    return torch.cat([info["check"], info["errors"].amin(1, keepdim=True), weights.amax(1, keepdim=True),
                      weights.square().sum(1, keepdim=True), info["valid"][:, None]/9], 1)


def gate_features(info):
    # 只能读取原四条，不能先看完扩池结果再决定是否花费这笔计算。
    menu = info["menu"]
    selected = take(info["x"], menu)
    common = selected[:, 0, :16]
    z = torch.cat([selected[:, :, 16:19], selected[:, :, 23:30], selected[:, :, -6:]], 2)
    summary = torch.cat([z.mean(1), z.amax(1), z.amin(1)], 1)
    base = take(info["base"], menu)
    forecast = take(info["forecast"][:, 2], menu)
    return torch.cat([common, context(info), summary, base, forecast], 1)


def pair_features(info, front):
    x = take(info["x"], front)
    # 同时给出正反两个方向的样本，不能靠“第一个位置”猜胜负。
    z = torch.cat([x[:, :, 16:], take(info["base"], front)[..., None],
                   take(info["forecast"][:, 2], front)[..., None]], 2)
    other = z.flip(1)
    common = torch.cat([x[:, 0, :16], context(info)], 1)
    return torch.cat([common[:, None].expand(-1, 2, -1), z, other, z-other, (z-other).abs()], 2)


def examples(data):
    cap, normal = data["cap"], data["normal"]
    extra = ~take(cap, data["menu"]).any(1) & (cap & outside(data["menu"], data["valid"])).any(1)
    target = torch.stack([cap, normal, cap & normal & data["proof"]], 2)
    batches = []
    for full in (False, True):
        front = ordered(scores(data, torch.full_like(extra, full)))[:, :2]
        y = take(target, front)
        batches.append((pair_features(data, front), (y & ~y.flip(1)).float()))
    return dict(gate=(gate_features(data)[:, None], extra[:, None, None].float()),
                head=tuple(torch.cat(pair, 1) for pair in zip(*batches)))


def decide_gate(model, info):
    prob = predict(model["gate"], gate_features(info)[:, None])[:, 0, 0]
    return prob, prob >= model["calibration"]["threshold"]


def correction(model, info, front):
    p = predict(model["head"], pair_features(info, front))
    p = p/p.sum(1, keepdim=True).clamp_min(1.)
    net = ((p[:, 1]-p[:, 0])*p.new_tensor(WEIGHTS)).sum(1)
    return p.flip(1).transpose(1, 2), net


def calibrate(model, cal):
    # 校准期给约三分之一的现场开放搜索，线上不看同批其他局。
    prob = predict(model["gate"], gate_features(cal)[:, None])[:, 0, 0]
    threshold = torch.quantile(prob, 2./3)
    expand = prob >= threshold
    n = torch.arange(len(prob))
    clean = cal["normal"]
    best = None
    for bonus in [k/200 for k in range(13)]:
        front = ordered(scores(cal, expand, bonus=bonus))[:, :2]
        _, net = correction(model, cal, front)
        for margin in [k/400 for k in range(21)]+[1.]:
            switch = net > margin
            use = front[n, switch.long()]
            normal, cap = clean[n, use], cal["cap"][n, use]
            joint = normal & cap & cal["proof"][n, use]
            lost = int((clean[:, 0] & ~normal).sum())
            value = int(12*cap.sum()+5*normal.sum()+3*joint.sum())
            key = (-max(0, lost-int(.09*clean[:, 0].sum())), value, -lost, -int(switch.sum()))
            if best is None or key > best:
                best = key
                rule = dict(threshold=float(threshold), margin=margin, bonus=bonus, opened=int(expand.sum()),
                            changed=int(switch.sum()), wins=int(clean[:, 0].sum()), lost=lost,
                            limited=int(cap.sum()), normal=int(normal.sum()), joint=int(joint.sum()))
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
            for seed in range(7300, 7305):
                generator = torch.Generator().manual_seed(seed)
                ix = torch.randint(len(x), (len(x),), generator=generator)
                heads.append(learn(x[ix], y[ix], a, b, seed, card))
            model[name] = heads
        model["device"] = card.device
    model["calibration"] = calibrate(model, cal)
    model["training"] = dict(n=len(train["x"]), scaleN=len(scale["x"]), calN=len(cal["x"]),
                             rows={k: len(x)*x.size(1) for k, (x, y) in data.items()},
                             positives={k: y.sum((0, 1)).int().tolist() for k, (x, y) in data.items()})
    model["trainSeconds"] = perf_counter()-start
    return model


def random_gate(x):
    key = (x[:, 0, [3, 4, 7, 8]]*3200).round().long() @ torch.tensor([1, 3201, 3201**2, 3201**3])
    return torch.tensor([torch.rand((), generator=torch.Generator().manual_seed(k+73000000)).item()
                         for k in key.tolist()]) < 1./3


def correct(model, info, raw):
    front = ordered(raw)[:, :2]
    probability, net = correction(model, info, front)
    switch = net > model["calibration"]["margin"]
    # 只修改前二顺序。分数是排序键，预测净胜另存，不能将交换后的值解释成概率。
    adjusted = raw.clone()
    rows = torch.where(switch)[0]
    a, b = front[rows].unbind(1)
    # 并列时用相邻浮点数保留严格的前二顺序，不能让第三名意外升到第二名。
    second = raw[rows, b]
    high = torch.full_like(second, torch.inf)
    tied = raw[rows].topk(3).values[:, 2] == second
    adjusted[rows, a] = torch.where(tied, torch.nextafter(second, high), second)
    adjusted[rows, b] = torch.maximum(raw[rows, a], torch.nextafter(adjusted[rows, a], high))
    return adjusted, front, probability, net


@torch.no_grad()
def review(model, model72, visible, old, opened, gpu):
    x = features(visible, old)
    info, scene = prepare(model72, x, old["pool"], old["menu"], old["valid"], opened, gpu, (0, 1, 2))
    chance, auto = decide_gate(model, info)
    random = random_gate(x)
    full, shut = torch.ones_like(auto), torch.zeros_like(auto)
    expanded = torch.stack([shut]*6+[random, full, auto, auto], 1)
    bonus = model["calibration"]["bonus"]
    groups = [scores(info, shut, k, bonus) for k in range(3)]
    # 为十组同场对照一次性执行并集。独立计时路径只为获准的行计算外援。
    expand(model72, info, scene, full, gpu)
    groups.extend(scores(info, mask, bonus=bonus) for mask in (random, full, auto))
    fixed, front, probability, net = correct(model, info, groups[-1])
    groups.append(fixed)
    all_scores = torch.cat([old["scores"][:, [0, 1, 9]], torch.stack(groups, 1)], 1)
    order = ordered(all_scores)
    assert torch.equal(order[:, :3, 0], old["choice"][:, [0, 1, 9]])
    assert torch.equal(order[:, 9, 0], front[torch.arange(len(net)), (net > model["calibration"]["margin"]).long()])
    keep = {k: old[k] for k in ("counts", "flat", "anchor", "state", "test", "same", "normal", "caps", "rank")}
    info.pop("x")
    info["base"][:, 0] += bonus
    return dict(**keep, **info, expanded=expanded, chance=chance, front=front, correction=probability,
                net=net, scores=all_scores, order=order, choice=order[:, :, 0])
