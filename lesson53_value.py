"""第53课。用同一开场下的真实执行结果学习绝对价值和相对次序。"""
from contextlib import closing, nullcontext

import torch

from lesson52_net import Trainer, design


def calibration(p, strict):
    """每条指令的同一个预测分别对照正常和受扰结局。十个等宽箱，1 归入最后一箱。"""
    y = strict.double()
    if y.ndim == p.ndim+1:
        p = p.unsqueeze(1).expand_as(y)
    if p.shape != y.shape or not p.isfinite().all() or (p < 0).any() or (p > 1).any():
        raise ValueError("需要与真实结果对应的有限概率")
    p = p.double()
    ids = (p*10).long().clamp_max(9)
    bins = []
    for i in range(10):
        mask = ids == i
        n = int(mask.sum())
        bins.append(dict(n=n, p=float(p[mask].mean()) if n else None,
                         rate=float(y[mask].mean()) if n else None))
    ece = sum(b["n"]*abs(b["p"]-b["rate"]) for b in bins if b["n"])/p.numel()
    return dict(n=p.numel(), brier=float((p-y).square().mean()), ece=ece, bins=bins)


def _features(x, model, card=None):
    mean, std, projection = [x.new_tensor(model[k]) for k in ("mean", "std", "projection")]
    flat = x.flatten(0, 1)
    hidden = design(flat, mean, std, projection, card)
    direct = ((flat-mean)/std).clamp(-5, 5)
    return torch.cat([hidden, direct], 1).unflatten(0, x.shape[:2])


def _solve(x, y, card):
    # 只在 CPU 上解小型正规方程。常数列不惩罚，成对作差时常数列恒为零。
    if not len(x):
        return x.new_zeros(x.size(1), y.size(1))
    left = torch.cat([x, y], 1).T
    gram = (card.product(left, x) if card else left @ x).double()
    matrix, target = gram.split([x.size(1), y.size(1)])
    matrix.diagonal().add_(.02*len(x))
    if x[0, 0] == 1:
        matrix[0, 0] = len(x)
    return torch.linalg.solve(matrix, target.T).float()


def _pairs(phi, strict):
    # 两行特征只在同一个现场、同一种真实干扰下比较。两条路同输或同赢都不提供顺序。
    wins = strict.bool()
    n, _, i, j = (wins[..., :, None] & ~wins[..., None, :]).nonzero(as_tuple=True)
    return phi[n, i]-phi[n, j]


def _guard(rank, cal):
    """只用校准集选保护分。正常旧胜局损失最多 5%，其余按两分支等权结果择优。"""
    old = cal["strict"][:, 0, 0].bool()
    best, choice = rank.max(1)
    diff = best-rank[:, 0]
    rows = torch.arange(len(old))
    grid = []
    for margin in (0., .02, .04, .08, .12, .16, .24, .32, .48, .64, .96, 1.5, 3., float(diff.max())+1):
        use = torch.where(best > rank[:, 0]+margin, choice, 0)
        passed = cal["strict"][rows, :, use].bool()
        hit = cal["hit"][rows, :, use]
        lost = int((old & ~passed[:, 0]).sum())
        value = float(.95*passed.float().mean()+.05*hit.float().mean())
        grid.append(dict(margin=margin, changed=int((use != 0).sum()), lost=lost, old=int(old.sum()),
                         eligible=20*lost <= int(old.sum()), value=value))
    winner = max((r for r in grid if r["eligible"]), key=lambda r: (r["value"], -r["lost"], -r["changed"]))
    return winner["margin"], grid


@torch.no_grad()
def predict(model, x):
    """预测不接收场地真值、故障编号、真实结果或校准开场。"""
    h = _features(x.float(), model)
    raw, hit = (h @ h.new_tensor(model["value"])).clamp(0, 1).unbind(-1)
    rank = (h @ h.new_tensor(model["pair"])).squeeze(-1)
    # 同一局里完全相同的特征沿用首次计算的分数，消除矩阵乘法尾数造成的假胜负。
    first = (x[:, :, None] == x[:, None]).all(-1).long().argmax(-1)
    raw, hit, rank = [v.gather(1, first) for v in (raw, hit, rank)]
    prob = (raw*model["slope"]+model["bias"]).clamp(0, 1)
    safe = rank.clone()
    safe[:, 0] += model["margin"]
    return dict(raw=raw, prob=prob, hit=hit, value=.95*prob+.05*hit, rank=rank, safe=safe)


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    """冻结隐层，分别拟合绝对执行结果与胜负差。标定和保护门槛只由独立校准集确定。"""
    x = train["x"].float()
    for data in (train, cal):
        z = data["x"]
        if (z.ndim != 3 or not len(z) or z.shape[1:] != (7, x.size(-1)) or not z.isfinite().all()
                or any(data[k].shape != (len(z), 2, 7) or not ((data[k] == 0) | (data[k] == 1)).all()
                       for k in ("strict", "hit"))):
            raise ValueError("需要每个开场的七个有限特征向量及两组执行标签")
    gen = torch.Generator().manual_seed(530)
    projection = torch.randn(x.size(-1)+1, 128, generator=gen)
    projection[:-1] /= x.size(-1)**.5
    projection[-1] *= .5
    model = dict(mean=x.mean((0, 1)).tolist(), std=x.std((0, 1), unbiased=False).clamp_min(.02).tolist(),
                 projection=projection.tolist(), samples=len(x), slope=1., bias=0., margin=0.)
    with closing(Trainer()) if gpu else nullcontext() as card:
        phi = _features(x, model, card)
        y = torch.stack([train["strict"], train["hit"]], -1).float().mean(1)
        model["value"] = _solve(phi.flatten(0, 1), y.flatten(0, 1), card).tolist()
        pairs = _pairs(phi, train["strict"])
        model["pair"] = _solve(pairs, pairs.new_ones(len(pairs), 1), card).tolist()
        model["pairs"] = len(pairs)
        model["device"] = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    predictions = predict(model, cal["x"])
    raw = predictions["raw"].double()
    target = cal["strict"].double().mean(1)
    # 非负斜率的仿射最小二乘标定，防止为了压低概率误差而把原有次序颠倒。
    u = raw-raw.mean()
    slope = ((u*(target-target.mean())).sum()/u.square().sum().clamp_min(1e-8)).clamp_min(0.)
    model["slope"] = float(slope)
    model["bias"] = float(target.mean()-slope*raw.mean())
    model["margin"], model["grid"] = _guard(predictions["rank"], cal)
    model["before"] = calibration(predictions["raw"], cal["strict"])
    model["after"] = calibration(predict(model, cal["x"])["prob"], cal["strict"])
    return model
