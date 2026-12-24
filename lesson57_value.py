"""第57课。先判断有没有限幅解，再问能否兼顾。用同一开场的成败训练新旧比较器。"""
from contextlib import closing, nullcontext

import torch

import lesson55_value as net
import lesson56_value as prior
from lesson52_net import Trainer

POLICIES = ("完整旧计划", "第56课同故障", "第56课按需", "第56课总扩充", "第56课保护",
            "分层判断", "邻近故障", "多条件验证", "成对选择", "有限保护")


def pairs(x):
    old = x[:, :8]
    new = x[:, 8:9].expand_as(old)
    delta = new[:, :, 16:]-old[:, :, 16:]
    return torch.cat([old, new[:, :, 16:], delta, delta.abs()], 2)


def targets(data):
    x, y = data["x"], data["strict"]
    if x.shape[1:] != (9, 50) or y.shape != (len(x), 4, 9) or not x.isfinite().all():
        raise ValueError("需要九条指令的可见特征与配对执行结果")
    state = prior.state_of(y)
    z = prior.summary(x)
    solved = state != 2
    cap = y[:, 1]
    diff = cap[:, :8] != cap[:, 8:]
    win = diff & cap[:, 8:]
    first = ~solved & cap[:, 8]
    if not solved.any() or not diff.any():
        raise ValueError("分层与成对训练需要限幅解和胜负不同的样本")
    features = pairs(x)
    return [(z, solved[:, None, None].float()),
            (z[solved], (state[solved] == 0)[:, None, None].float()),
            (features, diff[..., None].float()),
            (features[diff][:, None], win[diff][:, None, None].float())], first


def factor(p):
    """旧三分类也能拆出同样的两个概率，用来单独衡量阈值变化。"""
    has = p[:, 0]+p[:, 1]
    return torch.stack([has, p[:, 0]/has.clamp_min(1e-8)], 1)


def parts(model, x):
    z = prior.summary(x)
    a, b = [net.estimate(model[k], z)[:, 0, 0] for k in ("has", "given")]
    return torch.stack([a, b], 1)


def classify(ab, cut):
    a, b = ab.unbind(-1)
    return torch.where(a >= cut[0], (b < cut[1]).long(), 2)


def thresholds(ab, truth):
    # 三类等权选阈值。并列时优先总正确数，再优先接近0.5的阈值。
    grid = torch.linspace(.1, .9, 33)
    cuts = torch.cartesian_prod(grid, grid)
    predicted = classify(ab[None], cuts.T[:, :, None])
    correct = predicted == truth
    recalls = torch.stack([correct[:, truth == i].float().mean(1) for i in range(3)], 1)
    if not recalls.isfinite().all():
        raise ValueError("校准题应覆盖三种局面")
    score = recalls.mean(1)+1e-5*correct.float().mean(1)-1e-7*(cuts-.5).abs().sum(1)
    return cuts[score.argmax()].tolist()


@torch.no_grad()
def fit(data, cal, *, gpu=True):
    train, first = targets(data)
    valid, _ = targets(cal)
    # 首次提供解很稀少，仅训练胜负方向时给这些开场三倍权重，校准题每例只用一次。
    if first.any():
        extra = pairs(data["x"])[first].reshape(-1, 1, train[3][0].size(-1)).repeat(2, 1, 1)
        a, b = train[3]
        train[3] = torch.cat([a, extra]), torch.cat([b, torch.ones(len(extra), 1, 1)])
    with closing(Trainer()) if gpu else nullcontext() as card:
        model = {key: net.learn(*a, *b, 570+i, card)
                 for i, (key, a, b) in enumerate(zip(("has", "given", "different", "winner"),
                                                    train, valid, strict=True))}
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    cut = thresholds(parts(model, cal["x"]), prior.state_of(cal["strict"]))
    return dict(**model, device=device, cut=cut, samples=len(data["x"]), first=int(first.sum()),
                threshold=0., margin=0.)


def compare(model, x, opponent):
    row = torch.arange(len(x))
    pair = pairs(x)[row, opponent][:, None]
    diff = net.estimate(model["different"], pair)[:, 0, 0]
    chance = net.estimate(model["winner"], pair)[:, 0, 0]
    return diff*chance, diff*(1-chance)


def validate(initial, e, samples):
    table = torch.cat([e["normal"][..., None], e["same"][..., None], samples], 2)
    return initial+.22*table.amin(2)+.10*table.mean(2)


def decide(model, old, visible, evidence):
    x = visible["x"]
    previous = prior.decide(old, visible, evidence)
    ab = parts(model, x)
    state = classify(ab, model["cut"])
    balanced = (previous["boundary"]/torch.tensor(old["calibrationCounts"]).clamp_min(1)).argmax(1)
    initial = .45*evidence["robust"]+.55*previous["joint"]
    local = validate(initial, evidence, evidence["near"])
    multi = validate(initial, evidence, evidence["caps"])
    best, opponent = multi[:, :8].max(1)
    win, loss = compare(model, x, opponent)
    pair = multi.clone()
    # 只改变8号相对于前八条中胜者的分差，旧候选彼此顺序保持不变。
    pair[:, 8] = best+(win-loss-model["threshold"])
    safe = pair.clone()
    safe[:, 0] += model["margin"]
    groups = [0, 6, 7, 8, 9]
    count = torch.where(state == 2, 9, 8)[:, None].expand(-1, 5)
    counts = torch.cat([previous["counts"][:, groups], count], 1)
    scores = torch.cat([previous["scores"][:, groups],
                        torch.stack([previous["scores"][:, 8], local, multi, pair, safe], 1)], 1)
    scores = scores.masked_fill(torch.arange(9) >= counts[:, :, None], -100.)
    order = scores.argsort(dim=2, descending=True, stable=True)
    return dict(pool=visible["pool"], balanced=balanced, scores=scores, order=order, choice=order[:, :, 0], counts=counts,
                state=state, flat=previous["state"], tuned=classify(factor(previous["boundary"]), model["oldCut"]),
                stages=ab, opponent=opponent, anchor=previous["choice"][:, 1],
                win=win, loss=loss, net=win-loss, **evidence)


def calibrate(cal, ranked):
    # 每次救回一个原八条全败的现场多计一分，同时扣除换错造成的限幅损失。
    cap = cal["strict"][:, 1]
    old = cap[torch.arange(len(cap)), ranked["opponent"]]
    new = cap[:, 8]
    first = new & ~cap[:, :8].any(1)
    eligible = ranked["state"] == 2
    grid = []
    for threshold in torch.linspace(-.30, .30, 61).tolist():
        use = eligible & (ranked["net"] > threshold)
        gain = int((use & new & ~old).sum())
        lost = int((use & old & ~new).sum())
        bonus = int((use & first).sum())
        grid.append(dict(threshold=threshold, gain=gain, lost=lost, bonus=bonus, uses=int(use.sum())))
    return max(grid, key=lambda d: (d["gain"]-d["lost"]+d["bonus"], -d["lost"], -abs(d["threshold"])))
