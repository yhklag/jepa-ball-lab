"""第56课。联合分布分解成旧解的概率与两个条件概率，所有得失都从四格表读出。"""
from contextlib import closing, nullcontext

import torch

import lesson55_value as prior
from lesson52_net import Trainer
from lesson55_world import challenge
from lesson56_world import matched

POLICIES = ("完整旧计划", "第55课初选", "第55课主动", "第55课保护", "联合概率",
            "各自找弱点", "同故障修复", "按需创造", "总是扩充", "有限保护")


def state_of(y):
    """原八条的能力边界。0 有共同解，1 无共同解但限幅有解，2 限幅无解。"""
    normal, cap = y[:, :2, :8].unbind(1)
    return (~(normal & cap).any(1)).long()+(~cap.any(1)).long()


def summary(x):
    original = x[:, :8]
    return torch.cat([original[:, 0], original[:, :, 23:].mean(1),
                      original[:, :, 23:].amax(1)], -1)[:, None]


def targets(data):
    x, y = data["x"], data["strict"]
    if x.ndim != 3 or x.shape[1:] != (8, 50) or y.shape != (len(x), 4, 8) or not x.isfinite().all():
        raise ValueError("需要原八条指令的可见特征和四组执行结果")
    joint = y[:, :2].all(1)
    old = joint[:, 0]
    pairs = prior.paired(x)[:, 1:]
    result = [(x[:, :1], old[:, None, None].float())]
    for condition in (old, ~old):
        if not condition.any():
            raise ValueError("新旧方案比较需要旧方案成功和失败两类开场")
        result.append((pairs[condition], joint[condition, 1:, None].float()))
    classes = torch.nn.functional.one_hot(state_of(y), 3).float()
    result.append((summary(x), classes[:, None]))
    return result


@torch.no_grad()
def fit(train, cal, *, gpu=True):
    fields = ("old", "ifWin", "ifLose", "boundary")
    with closing(Trainer()) if gpu else nullcontext() as card:
        model = {key: prior.learn(*a, *b, 560+i, card)
                 for i, (key, a, b) in enumerate(zip(fields, targets(train), targets(cal), strict=True))}
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与训练矩阵，CPU 解输出层" if card else "CPU"
    return dict(**model, device=device, samples=len(train["x"]), margin=0.)


def cells(p, win, lose):
    # 旧方案成功时，新方案仍成功的概率是 win。旧方案失败时，救回概率是 lose。
    return torch.stack([p*win, p*(1-win), (1-p)*lose, (1-p)*(1-lose)], -1)


def predict(model, x):
    p = prior.estimate(model["old"], x[:, :1]).squeeze(-1)
    pairs = prior.paired(x)
    win, lose = [prior.estimate(model[name], pairs).squeeze(-1) for name in ("ifWin", "ifLose")]
    same = (x == x[:, :1]).all(-1)
    four = cells(p, win.masked_fill(same, 1.), lose.masked_fill(same, 0.))
    both, lost, saved, _ = four.unbind(-1)
    prob = prior.estimate(model["boundary"], summary(x))[:, 0].clamp_min(1e-6)
    prob = prob/prob.sum(1, keepdim=True)
    return dict(four=four, joint=both+saved, net=saved-lost, boundary=prob, state=prob.argmax(1))


def inspect(old, previous, opened, d, gpu):
    pool, x = d["pool"], d["x"]
    stress = challenge(opened, pool, gpu)[:, 1]
    ref = prior.decide(old, previous, x[:, :8], stress[:, None, :8].expand(-1, 2, -1, -1))
    n = torch.arange(len(pool))
    anchor = ref["choice"][:, 4]
    test = stress[n, anchor, :2]
    same = matched(opened, pool, test, gpu)
    torch.testing.assert_close(same[n, anchor], stress[n, anchor, 5])
    return dict(test=test, same=same, normal=stress[..., 4], own=stress[..., 5],
                reference=ref["scores"][:, [0, 4, 6, 7]], oldJoint=ref["joint"],
                implied=ref["joint"][:, :1]+ref["net"], robust=prior.previous.predict(previous, x)["robust"])


def decide(model, visible, evidence):
    info = predict(model, visible["x"])
    initial = .45*evidence["robust"]+.55*info["joint"]
    # 两种审查共用相同权重与初选。只替换受扰预演这一项。
    def repair(probe):
        return initial+.22*probe+.10*torch.minimum(probe, evidence["normal"])

    own, same = repair(evidence["own"]), repair(evidence["same"])
    allowed = info["state"] == 2
    counts = torch.full((len(same), len(POLICIES)), 8, dtype=torch.long)
    counts[:, 7] += allowed
    counts[:, 8] = 9
    counts[:, 9] += allowed
    guarded = same.clone()
    guarded[:, 0] += model["margin"]
    scores = torch.cat([torch.nn.functional.pad(evidence["reference"], (0, 1)),
                        torch.stack([initial, own, same, same, same, guarded], 1)], 1)
    scores = scores.masked_fill(torch.arange(9) >= counts[:, :, None], -100.)
    order = scores.argsort(dim=2, descending=True, stable=True)
    return dict(pool=visible["pool"], scores=scores, order=order, choice=order[:, :, 0],
                counts=counts, **info, **evidence)
