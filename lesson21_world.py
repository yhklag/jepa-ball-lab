"""第二十一课配对试题。改变旧指令，控制球的可见历史完全相同。"""
import math

import torch

from lesson3 import generator
from lesson16_world import advance, unit
from lesson20_world import STEPS

DIRECTIONS = ("右", "右下", "下", "左下", "左", "左上", "上", "右上")
LEVELS = (.675, 1.35, 2.025)
LAST = STEPS - 1


def openings(n, seed):
    """先用相同的即时试射制造不同运动背景。最后一次试射后没有未完成指令。"""
    rng = generator(seed)
    x = 8 + 16 * torch.rand(n, 2, generator=rng)
    v = unit(2 * math.pi * torch.rand(n, generator=rng))
    actions = torch.zeros(n, STEPS, 2)
    actions[:, [2, 6, 10, 16]] = 1.35 * unit(2 * math.pi * torch.rand(n, 4, generator=rng))
    path = [x]
    spin, drag = torch.zeros(n), torch.full((n,), .12)
    for t in range(LAST):
        x, v, _ = advance(x, v + actions[:, t], spin, drag)
        path.append(x)
    return torch.stack(path, 1), actions, v


def grid(n, delays):
    """每个开场交叉所有方向、力度、发令时刻。行顺序用来定位精确匹配的伴侣。"""
    return torch.cartesian_prod(torch.arange(n), torch.arange(8), torch.arange(3),
                                torch.tensor(delays)).T


def pushes(direction, level):
    # 先生成四个方向再取负，保证相反方向的推力逐位互为相反数。
    axes = unit(torch.arange(4) * (math.pi / 4))
    return torch.cat([axes, -axes])[direction] * torch.tensor(LEVELS)[level, None]


def outcome(opening, index):
    """第 31 帧之前球不受这条指令影响，只在最后一步执行。仅供评分和揭晓。"""
    path, _, velocity = opening
    background, direction, level, _ = index
    v = velocity[background] + pushes(direction, level)
    return advance(path[background, -1], v, torch.zeros(len(v)), torch.full((len(v),), .12))[0]
