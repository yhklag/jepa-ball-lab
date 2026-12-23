"""第三十九课。场景生成与结构推断。控制器只拿到灰度帧及已执行的推力。"""
from functools import lru_cache

import torch

from lesson3 import generator
from lesson36 import centers
from lesson36_world import scene
from lesson39_world import move

WORLDS = ("单竖板", "倾斜挡板", "双挡板", "缺口挡板", "移动挡板")
SAMPLES = 12


@lru_cache(maxsize=1)
def library():
    """五类已给出的解释，各 12 个原型。结构编号不作为决策输入。"""
    rows = [[] for _ in WORLDS]
    absent = [0, 1, 0, 0, 0]
    for x in (14, 16, 18):
        for side in (-1, 1):
            for j in (0, 1):
                a, b = 9+side*2-j*2, 23+side*2+j*2
                rows[0].append([[x, a, b, 0, 0], absent])
                rows[1].append([[x, 8-j, 24+j, side*(.25+.16*j), 0], absent])
                pair = [[4, 18+3*j], [14-3*j, 28]]
                if side == 1:
                    pair.reverse()
                rows[2].append([[x-4.5, *pair[0], 0, 0], [x+4.5, *pair[1], 0, 0]])
                mid = 16+side*(2+3*j)
                rows[3].append([[x, 4, mid-2.5, 0, 0], [x, mid+2.5, 28, 0, 0]])
                top = (5 if side == 1 else 17)-j
                rows[4].append([[x, top, top+10+j, 0, side*(.12+.02*j)], absent])
    return torch.tensor(rows, dtype=torch.float32)


def exam(n, seed, world):
    """真值围绕原型连续扰动，测试的几何参数不直接出现在假设库里。"""
    opening = scene(n, seed, 4)
    u = torch.rand(n, 6, generator=generator(39000000+seed))
    wall = library()[world, (u[:, 0]*12).long()].clone()
    wall[:, :, 0] += .4*(u[:, 1:2]-.5)
    wall[:, :, 1] += u[:, 2:3]-.5
    wall[:, :, 2] += u[:, 3:4]-.5
    if world == 1:
        wall[:, 0, 3] += .04*(u[:, 4]-.5)
    if world == 4:
        wall[:, 0, 4] += .012*(u[:, 5]-.5)
    return opening, wall


def read(images):
    xy = centers(images)
    v = xy.diff(dim=1)
    # 通常用末三帧降低像素误差。刚转弯时优先用最新的一步。
    last = torch.where((v[:, -1]-v[:, -2]).abs() > .10, v[:, -1], v[:, -2:].mean(1))
    return xy[:, -1], last


def update(error, pos, velocity, action, images, start, locked):
    """只用已经执行的一段累积证据。允许保留多种解释，也允许旧解释重新获得支持。"""
    bank = library().flatten(0, 1)
    tracks, _, _ = move(pos[:, None], (velocity+action)[:, None], bank[None], start)
    gap = (tracks-centers(images)[:, None]).norm(dim=-1)
    # 反弹后轨迹会快速分叉。限制单段的影响，并扣除所有解释都无法避免的读数误差。
    fit = gap.clamp_max(5).mean(-1)
    error = error+(fit-fit.amin(1, keepdim=True)).clamp_max(2.)
    mismatch = error[:, :12].amin(1)-error.amin(1)
    alert = mismatch > .7
    # 从竖板先验出发，异常时放宽对其他结构的惩罚。锁定组只允许旧结构参与决策。
    prior = torch.where(alert, 0., 1.8)
    logits = -error/.32
    logits[:, 12:] -= prior[:, None]
    if locked:
        logits[:, 12:] = -torch.inf
    weights = logits.softmax(-1)
    prob = weights.view(-1, len(WORLDS), 12).sum(-1)
    # 等距分位点保留高权重原型，重复抽中的原型按出现次数参与风险计算。
    q = (torch.arange(SAMPLES)+.5)/SAMPLES
    ids = torch.searchsorted(weights.cumsum(1), q.expand(len(pos), -1).contiguous()).clamp_max(len(bank)-1)
    kind = prob.argmax(1)
    best = logits.view(-1, len(WORLDS), 12)[torch.arange(len(pos)), kind].argmax(1)
    return error, dict(walls=bank[ids], prob=prob, kind=kind, guess=library()[kind, best],
                       alert=alert, mismatch=mismatch)
