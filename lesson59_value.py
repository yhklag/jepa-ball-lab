"""第59课。对齐训练对手，同局学顺序，固定改道次数检验分歧的价值。"""
from contextlib import closing, nullcontext

import torch

import lesson57_value as v57
import lesson58_value as prev
from lesson52_net import Trainer
from lesson53_value import _features, _solve
from lesson55_value import learn, estimate

POLICIES = ("完整旧计划", "放行即用", "第58课分歧", "全部对手", "首选对手", "逐条估值",
            "胜负排序", "等额随机", "等额均值", "等额分歧", "在线拒绝")
N = 128


def challenge(cap, opponent, allowed):
    """第九条与前八条的比较。胜负仅计一方严格通过的情况。"""
    new = cap[:, 8]
    old = cap[torch.arange(len(cap)), opponent]
    return dict(all=[int((~cap[:, :8] & new[:, None]).sum()), int((cap[:, :8] & ~new[:, None]).sum())],
                top=[int((~old & new).sum()), int((old & ~new).sum())],
                open=[int((allowed & ~old & new).sum()), int((allowed & old & ~new).sum())])


def duel(data):
    opp, cap = data["opponent"], data["strict"][:, 1]
    n = torch.arange(len(cap))
    old, new = cap[n, opp], cap[:, 8]
    y = torch.stack([new & ~old, old & ~new], 1).float()
    return v57.pairs(data["x"])[n, opp][:, None], y[:, None]


def utility(normal, cap, proof):
    return normal.float()+cap.float()+(normal & cap & proof).float()


def comparisons(y, valid):
    return ((y[:, :, None] > y[:, None, :]) & valid[:, :, None] & valid[:, None, :]).nonzero(as_tuple=True)


def features(x, evidence):
    return torch.cat([prev.features(x, evidence), evidence["caps"]], 2)


def tasks(data):
    x = features(data["x"], data)
    y = utility(*data["strict"][:, :2].unbind(1), data["proof"])
    return x, y, torch.arange(9) < 8+data["allowed"][:, None]


def predictions(models, x, allowed):
    point = torch.stack([estimate(h, x)[:, :, 0] for h in models], 2).mean(2)
    members = torch.stack([(_features(x, h) @ x.new_tensor(h["ranking"])).squeeze(2) for h in models], 2)
    rank = members.mean(2)
    other = rank.clone()
    other[:, 0] = -torch.inf
    other[~allowed, 8] = -torch.inf
    proposal = other.argmax(1)
    return dict(point=point, rank=rank, members=members, proposal=proposal,
                **prev.disagreement(members, proposal))


def calibrate(info, data, y):
    """只在校准题选门槛。约束正常旧胜损失不超过5%，同分时优先保护原方案。"""
    normal = data["strict"][:, 0]
    lower = info["lower"]
    candidates = torch.cat([lower.new_zeros(1), lower[lower > 0].unique()])
    options = []
    n = torch.arange(len(y))
    for t in candidates:
        j = torch.where(lower > t, info["proposal"], 0)
        lost = int((normal[:, 0] & ~normal[n, j]).sum())
        if 20*lost <= int(normal[:, 0].sum()):
            options.append(dict(margin=float(t), lost=lost, total=int(y[n, j].sum()), changes=int((j != 0).sum())))
    return max(options, key=lambda v: (v["total"], -v["lost"], -v["changes"], -v["margin"]))


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    x, y, valid = tasks(train)
    z, check, mask = tasks(cal)
    models = []
    with closing(Trainer()) if gpu else nullcontext() as card:
        best = learn(*duel(train), *duel(cal), 572, card)
        for seed in range(590, 595):
            ids = torch.randint(len(x), (len(x),), generator=torch.Generator().manual_seed(10000+seed))
            a, b, ok = x[ids], y[ids], valid[ids]
            # 同一抽样、投影和正规化。逐条头拟合得分比例，排序头拟合胜者减败者的分差为1。
            h = learn(a[ok][:, None], b[ok][:, None, None]/3, z[mask][:, None],
                      check[mask][:, None, None]/3, seed, card)
            phi = _features(a, h, card)
            n, i, j = comparisons(b, ok)
            diff = phi[n, i]-phi[n, j]
            h["ranking"] = _solve(diff, diff.new_ones(len(diff), 1), card).tolist()
            models.append(h)
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    info = predictions(models, z, cal["allowed"])
    review = calibrate(info, cal, check)
    peers = torch.stack([torch.rand(len(z), generator=torch.Generator().manual_seed(590)),
                         info["mean"], info["lower"]], 1)[:N-1]
    counts = [challenge(d["strict"][:, 1], d["opponent"], d["allowed"]) for d in (train, cal)]
    return dict(best=best, models=models, samples=len(x), device=device, peers=peers.tolist(),
                calibration=review, margin=review["margin"], training=counts[0], validation=counts[1])


def positions(model, info, seed):
    """正式每个场景各128局。交互题用127局固定校准同伴，完全不看结局。"""
    mean, lower = info["mean"], info["lower"]
    if isinstance(seed, int) and len(mean) % N == 0:
        noise = torch.rand(N, generator=torch.Generator().manual_seed(590000+seed)).repeat(len(mean)//N)
        scores = torch.stack([noise, mean, lower], 1).view(-1, N, 3)
        return scores.argsort(dim=1, descending=True, stable=True).argsort(1).view(-1, 3)+1
    noise = torch.stack([torch.rand((), generator=torch.Generator().manual_seed(590000+s))
                         for s in torch.as_tensor(seed).reshape(-1).tolist()])
    scores = torch.stack([noise, mean, lower], 1)
    return 1+(mean.new_tensor(model["peers"])[None] > scores[:, None]).sum(1)


def decide(model, visible, ref, seed, seats):
    x, opponent = visible["x"], ref["opponent"]
    allowed = ref["state"] == 2
    match = v57.pairs(x)[torch.arange(len(x)), opponent][:, None]
    out = estimate(model["best"], match)[:, 0]
    gain, drop = (out/out.sum(1, keepdim=True).clamp_min(1)).unbind(1)
    base = ref["scores"][:, 5].clone()
    base[:, 8] = base[:, :8].amax(1)+(gain-drop)
    info = predictions(model["models"], features(x, ref), allowed)
    pos = positions(model, info, seed)
    # 固定同一备选。配额实验即使分差为负也要换够次数。在线组只读本局与已冻结的门槛。
    def choose(change):
        score = info["rank"].clone()
        j = torch.where(change, info["proposal"], 0)
        score[torch.arange(len(j)), j] = score.amax(1)+1
        return score

    scores = torch.stack([*ref["scores"][:, [0, 1, 9, 4]].unbind(1), base, info["point"], info["rank"],
                          *(choose(p <= seats) for p in pos.T), choose(info["lower"] > model["margin"])], 1)
    counts = (8+allowed[:, None]).expand(-1, len(POLICIES)).clone()
    counts[:, 0] = 8
    scores.masked_fill_(torch.arange(9) >= counts[:, :, None], -100.)
    order = scores.argsort(dim=2, descending=True, stable=True)
    kept = {k: ref[k] for k in ("pool", "state", "flat", "stages", "anchor", "test", "same", "normal",
                                "ratios", "caps", "opponent", "gain", "drop")}
    return dict(**kept, **info, bestGain=gain, bestDrop=drop, positions=pos, seats=torch.full_like(opponent, seats),
                scores=scores, counts=counts, order=order, choice=order[:, :, 0])
