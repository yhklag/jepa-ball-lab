"""第十四课的出题器。仅在实验结束后才公开轴和系数。"""

import random

import torch

from physics import FUTURE, RADIUS, SIZE


def secret(seed):
    rng = random.Random(21000000 + seed)
    return rng.randrange(2), rng.uniform(.115, .175) * rng.choice((-1, 1))


def bend(pos, speed, push, axis, k):
    """一个方向的速度控制垂直方向的加速度。推力只施加一次。"""
    v = speed + push
    path = []
    for _ in range(FUTURE):
        v[:, 1 - axis] += k * v[:, axis].square()
        pos = pos + v
        low, high = pos < RADIUS, pos > SIZE - RADIUS
        pos = torch.where(low, 2 * RADIUS - pos, pos)
        pos = torch.where(high, 2 * (SIZE - RADIUS) - pos, pos)
        v = torch.where(low | high, -v, v)
        path.append(pos)
    return torch.stack(path, 1)
