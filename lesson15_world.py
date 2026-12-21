"""第十五课的出题器。自旋只属于球，画面不画任何标记。"""

import math

import torch

from physics import FUTURE, RADIUS, SIZE

DEGREES = 8.


def spins(n, rng):
    return 2.4 * torch.rand(n, generator=rng) - 1.2


def twins(rng):
    direction = 1 if torch.rand((), generator=rng) < .5 else -1
    return direction * torch.tensor([1., -1.]) * (.65 + .5 * torch.rand(2, generator=rng))


def fly(pos, speed, push, spin, steps=FUTURE):
    """离开准备段后，速度方向每帧转动 8° × 自旋读数。屏幕向下为正。"""
    angle = spin * math.radians(DEGREES)
    c, s = angle.cos(), angle.sin()
    v = speed + push
    path = []
    for _ in range(steps):
        u, w = v.unbind(-1)
        v = torch.stack((c * u - s * w, s * u + c * w), -1)
        pos = pos + v
        low, high = pos < RADIUS, pos > SIZE - RADIUS
        pos = torch.where(low, 2 * RADIUS - pos, pos)
        pos = torch.where(high, 2 * (SIZE - RADIUS) - pos, pos)
        v = torch.where(low | high, -v, v)
        path.append(pos)
    return torch.stack(path, 1)
