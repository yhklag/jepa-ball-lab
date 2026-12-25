"""第70课。保留四条路线，在同一现场比较行动价值。"""
from contextlib import closing, nullcontext
from time import perf_counter

import torch

from lesson52_net import Trainer
from lesson55_value import learn, estimate
import lesson69_value as last

POLICIES = ("完整旧计划", "放行即用", "上课审查", "二选一", "原前四", "互补四条", "联合比较", "关键经验", "旧胜保护")
# 正常、限幅、完全失效、偏转、三条件共同严格、正常进球。完全失效无法靠换路改变。
WEIGHTS = (.29, .45, 0., .06, .14, .06)
FACTOR = 4


def take(x, ids):
    return x[torch.arange(len(x))[:, None], ids]


def features(visible, ref):
    """只接收可见历史、候选和执行前的预测。第69课为判卷补算的全池压力不在这里。"""
    return torch.cat([visible["x"], ref["normal"][..., None], ref["same"][..., None],
                      ref["caps"], ref["rank"][..., None]], 2)


def complement(x, valid, old_four):
    """固定退路和原提议。再找能补上预演弱项、指令不同的两条。"""
    ids = old_four[:, :2].sort(1).values
    assert (ids[:, 0] == 0).all() and (ids[:, 1] > 0).all()
    allowed = torch.arange(9) < valid[:, None]
    # 第53课四条件预演、两次完整末推预演和后续同场压力估计。
    p = torch.cat([x[:, :, 23:27], x[:, :, 28:30], x[:, :, -5:-1]], 2)
    low = p.masked_fill(~allowed[..., None], torch.inf).amin(1, keepdim=True)
    high = p.masked_fill(~allowed[..., None], -torch.inf).amax(1, keepdim=True)
    profile = ((p-low)/(high-low).clamp_min(.05)).clamp(0, 1)
    cmd = x[:, :, 16:19]
    for _ in range(2):
        best = take(profile, ids).amax(1, keepdim=True)
        gain = (profile-best).relu().mean(2)
        diff = cmd[:, :, None]-take(cmd, ids)[:, None]
        distance = diff.norm(dim=3).amin(2).clamp_max(1)
        score = .55*gain+.25*profile.mean(2)+.20*distance
        mask = allowed.scatter(1, ids, False)
        j = score.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        ids = torch.cat([ids, j], 1)
    return ids


def compare(x):
    """同一套网络逐行输出。每条路线同时看到另外三条的平均和最强预演。"""
    z = torch.cat([x[:, :, 16:19], x[:, :, 23:32], x[:, :, -5:]], 2)
    other = z[:, None].expand(-1, 4, -1, -1)
    best = other.masked_fill(torch.eye(4, dtype=torch.bool)[None, :, :, None], -torch.inf).amax(2)
    mean = (z.sum(1, keepdim=True)-z)/3
    return torch.cat([x, z-mean, z-best, (z-best).abs()], 2)


def example(visible, ref, old_four, valid, strict, hit, proof):
    x = features(visible, ref)
    ids = complement(x, valid, old_four)
    y = take(strict.transpose(1, 2), ids)
    assert (y[:, :, 2] == y[:, :1, 2]).all()
    joint = y[:, :, 0] & y[:, :, 1] & take(proof, ids)
    labels = torch.cat([y, joint[..., None], take(hit[:, 0], ids)[..., None]], 2).float()
    return dict(x=take(x, ids), y=labels, ids=ids)


def critical(y):
    cap = y[:, :, 1]
    return cap.amax(1) != cap.amin(1)


def predict(heads, x):
    return torch.stack([estimate(h, x) for h in heads]).mean(0)


def score(p):
    return (p*p.new_tensor(WEIGHTS)).sum(2)


def threshold(raw, y, ids):
    # 在独立校验题上选择退路加分。旧胜损失约束只在校验集上生效。
    normal, cap = y[:, :, 0].bool(), y[:, :, 1].bool()
    wins = int(normal[:, 0].sum())
    best = None
    for fee in [i/400 for i in range(81)]+[1.]:
        scores = raw.clone()
        scores[:, 0] += fee
        tied = scores == scores.amax(1, keepdim=True)
        j = ids.masked_fill(~tied, 9).argmin(1)
        n = torch.arange(len(j))
        lost = int((normal[:, 0] & ~normal[n, j]).sum())
        if 10*lost > wins:
            continue
        limited, clean = int(cap[n, j].sum()), int(normal[n, j].sum())
        key = 2*limited+clean, -lost, -int((j != 0).sum())
        if best is None or key > best:
            best = key
            rule = dict(fee=fee, wins=wins, lost=lost, limited=limited, clean=clean, used=-key[2])
    return rule


@torch.no_grad()
def fit(train, scale, cal, gpu=True):
    x, y = train["x"], train["y"]
    sx, sy = scale["x"], scale["y"]
    key = critical(y)
    # 按开场抽样，四条路线始终在一起。等样本数、等模型数，不改变校正集的自然频率。
    weights = 1.+(FACTOR-1)*key.float()
    model = {}
    with closing(Trainer()) if gpu else nullcontext() as card:
        for name in ("point", "joint", "key"):
            a, b = (x, sx) if name == "point" else (compare(x), compare(sx))
            prob = weights if name == "key" else torch.ones_like(weights)
            heads = []
            for seed in range(7000, 7005):
                g = torch.Generator().manual_seed(seed)
                idx = torch.multinomial(prob, len(x), replacement=True, generator=g)
                heads.append(learn(a[idx], y[idx], b, sy, seed, card))
            model[name] = heads
        raw = score(predict(model["key"], compare(cal["x"])))
        model["calibration"] = threshold(raw, cal["y"], cal["ids"])
        model["device"] = card.device if card else "CPU"
    model["training"] = dict(n=len(x), critical=int(key.sum()), factor=FACTOR, scaleN=len(sx),
                             calN=len(raw), weightedShare=float(weights[key].sum()/weights.sum()))
    return model


def rank(ids, scores):
    values = scores.new_full((len(ids), 9), -10.).scatter_(1, ids, scores)
    return values, values.argsort(dim=1, descending=True, stable=True)


@torch.no_grad()
def decide(model, upstream, visible, ref, opened, gpu, clock=None, audit=None):
    timer = {}
    old = last.decide(*upstream, visible, ref, opened, gpu, timer)
    start = perf_counter()
    old_four, valid = old["order"][:, 8, :4], old["valid"]
    x = features(visible, ref)
    ids = complement(x, valid, old_four)
    built = perf_counter()
    context = compare(take(x, ids))
    key = predict(model["key"], context)
    raw = score(key)
    evaluated = perf_counter()
    guarded = raw.clone()
    guarded[:, 0] += model["calibration"]["fee"]
    final = rank(ids, guarded)
    end = perf_counter()
    if clock is not None:
        clock.update(common=timer["common"], prior=timer["layer"], base=timer["final"],
                     final=timer["final"]+end-start, total=end-start, layer=end-start,
                     search=built-start, infer=evaluated-built, guard=end-evaluated, opened=len(ids))
    # 下面是对照，不能进入最终决策或额外用时。
    if audit is not None:
        size = len(ids)//6
        pause = slice(4*size, 5*size)
        audit.update(x=x[pause], **{k: old[k][pause] for k in (
            "localProposal", "fullProposal", "initialValue", "searchValue", "reopen")})
    point = predict(model["point"], x)
    joint = predict(model["joint"], context)
    single = score(point)
    groups = [rank(menu, single.gather(1, menu)) for menu in (ids[:, :2], old_four, ids)]
    groups.extend([rank(ids, score(joint)), rank(ids, raw), final])
    scores, order = [torch.cat([old[k][:, [0, 1, 8]], torch.stack(rows, 1)], 1)
                     for k, rows in zip(("scores", "order"), zip(*groups), strict=True)]
    choice = order[:, :, 0]
    assert torch.equal(ids[:, 1], old["proposal"]) and (ids < valid[:, None]).all()
    kept = {k: old[k] for k in ("pool", "counts", "state", "flat", "anchor", "test", "same",
                                "normal", "caps", "rank", "valid")}
    return dict(**kept, scores=scores, order=order, choice=choice, oldFour=old_four, four=ids,
                oldProposal=ids[:, 1], oldPick=choice[:, 2], point=point, joint=joint, key=key,
                margin=raw[:, 1:].amax(1)-raw[:, 0])
