"""第58课。去掉首次解奖励，直接学习三条件共同成功，比较五个模型对改道的意见。"""
from contextlib import closing, nullcontext

import torch

import lesson57_value as last
from lesson52_net import Trainer
from lesson55_value import estimate, learn

POLICIES = ("完整旧计划", "放行即用", "第57课成对", "取消奖励", "实际净收益",
            "原八条首选", "独立相乘", "直接联合", "只看均值", "分歧拒绝")


def labels(strict, proof):
    normal, cap = strict[:, :2].unbind(1)
    trials = torch.stack([normal, proof, cap], -1)
    return torch.cat([trials, trials.all(-1, keepdim=True)], -1).float()


def features(x, evidence):
    """只读可见特征与第16帧的假想复核，所有候选承受相同挑战。"""
    ratio, angle = evidence["test"].unbind(1)
    test = torch.stack([ratio, angle/45], 1)[:, None].expand(-1, 9, -1)
    return torch.cat([x, test, evidence["normal"][..., None], evidence["same"][..., None]], 2)


def training(data):
    tasks, _ = last.targets(data)
    x, y = data["x"], data["strict"]
    if data["proof"].shape != (len(x), 9):
        raise ValueError("每个候选都需要原故障判卷")
    old, new = y[:, 1, :8], y[:, 1, 8:]
    signed = torch.stack([new & ~old, old & ~new], -1).float()
    return [tasks[2], tasks[3], (last.pairs(x), signed),
            (features(x, data), labels(y, data["proof"]))]


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    a, b = training(train), training(cal)
    with closing(Trainer()) if gpu else nullcontext() as card:
        # 前两个头沿用第57课对应的投影种子，获胜方向不再重复抽取首次解。
        model = {name: learn(*a[i], *b[i], seed, card)
                 for i, (name, seed) in enumerate((("different", 572), ("winner", 573), ("value", 572)))}
        models = []
        x, y = a[3]
        for seed in range(580, 585):
            # 按整局有放回抽取，保持同一局的九条指令和三种条件配对。
            ids = torch.randint(len(x), (len(x),), generator=torch.Generator().manual_seed(10000+seed))
            models.append(learn(x[ids], y[ids], *b[3], seed, card))
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    return dict(**model, models=models, samples=len(x), device=device, margin=0.)


def opinions(model, visible, evidence, opponent):
    x = visible["x"]
    win, loss = last.compare(model, x, opponent)
    pairs = last.pairs(x)[torch.arange(len(x)), opponent][:, None]
    value = estimate(model["value"], pairs)[:, 0]
    # 胜负互斥，分别校准后若总和超过1，等比例缩放，差值符号不变。
    gain, drop = (value/value.sum(1, keepdim=True).clamp_min(1)).unbind(1)
    z = features(x, evidence)
    estimates = torch.stack([estimate(m, z) for m in model["models"]], 2)
    singles, members = estimates[..., :3], estimates[..., 3]
    return dict(plainWin=win, plainLoss=loss, gain=gain, drop=drop, probs=singles.mean(2),
                product=singles.prod(3).mean(2), members=members, joint=members.mean(2))


def disagreement(members, proposal):
    # 对同一模型内的差值算分歧，保留新旧估值的相关性。
    deltas = members[torch.arange(len(proposal)), proposal]-members[:, 0]
    mean, sd = deltas.mean(1), deltas.std(1, unbiased=False)
    return dict(deltas=deltas, mean=mean, sd=sd, lower=mean-sd)


def guard(info, cal):
    """用校准题选共用门槛，正常旧胜损失最多5%，优先三项同过，再看正常、限幅总和。"""
    normal, cap, triple = labels(cal["strict"], cal["proof"])[:, :, [0, 2, 3]].bool().unbind(2)
    n = torch.arange(len(normal))
    options = []
    for margin in (0., .005, .01, .02, .03, .04, .05, .06, .08, .10, .12, .16, .20, .25, .30, .40, .60, 1.):
        j = torch.where(info["lower"] > margin, info["proposal"], 0)
        lost = int((normal[:, 0] & ~normal[n, j]).sum())
        if 20*lost <= int(normal[:, 0].sum()):
            options.append(dict(margin=margin, lost=lost, triple=int(triple[n, j].sum()),
                                passed=int(normal[n, j].sum()+cap[n, j].sum()), changes=int((j != 0).sum())))
    return max(options, key=lambda v: (v["triple"], v["passed"], -v["lost"], -v["changes"], -v["margin"]))


def decide(model, previous, visible, evidence):
    ref = last.decide(*previous, visible, evidence)
    base = ref["scores"][:, 7].clone()
    base[:, 8] = -100.
    best, opponent = base.max(1)
    info = opinions(model, visible, evidence, opponent)
    allowed = ref["state"] == 2
    counts = torch.full((len(base), len(POLICIES)), 8, dtype=torch.long)
    counts[:, [1, 2, 3, 4, 6, 7, 8, 9]] += allowed[:, None]

    def switch(delta):
        score = base.clone()
        score[:, 8] = best+delta
        return score

    joint = info["joint"].clone()
    joint[~allowed, 8] = -100.
    proposal = joint.argmax(1)
    review = disagreement(info["members"], proposal)

    def guarded(advantage):
        score = joint.clone()
        hold = advantage <= model["margin"]
        score[hold, 0] = score[hold].amax(1)
        return score

    # 相同分数按编号稳定排序。放行即用是覆盖选择，不把排序分解释成概率。
    scores = torch.stack([ref["scores"][:, 0], switch(1.), ref["scores"][:, 8],
                          switch(info["plainWin"]-info["plainLoss"]), switch(info["gain"]-info["drop"]),
                          base, info["product"], joint, guarded(review["mean"]), guarded(review["lower"])], 1)
    scores.masked_fill_(torch.arange(9) >= counts[:, :, None], -100.)
    order = scores.argsort(dim=2, descending=True, stable=True)
    kept = {k: ref[k] for k in ("pool", "state", "flat", "stages", "anchor", "win", "loss", "test",
                                "same", "normal", "ratios", "caps")}
    return dict(**kept, **info, **review, opponent=opponent, proposal=proposal, scores=scores,
                counts=counts, order=order, choice=order[:, :, 0])
