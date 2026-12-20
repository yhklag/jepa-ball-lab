"""第十三课的出题端。隐藏参数只供生成视频和实验结束后核对。"""

import math
import random

import torch

from physics import FUTURE, RADIUS, SIZE


def secret(seed):
    rng = random.Random(11000000 + seed)
    return math.radians(rng.uniform(7, 11) * rng.choice((-1, 1)))


def turning(pos, speed, push, angle):
    """每个时间步先转动速度，再移动。正角在屏幕上沿顺时针方向。"""
    c, s = math.cos(angle), math.sin(angle)
    rotation = pos.new_tensor([[c, s], [-s, c]])
    v = speed + push
    path = []
    for _ in range(FUTURE):
        v = v @ rotation
        pos = pos + v
        low, high = pos < RADIUS, pos > SIZE - RADIUS
        pos = torch.where(low, 2 * RADIUS - pos, pos)
        pos = torch.where(high, 2 * (SIZE - RADIUS) - pos, pos)
        v = torch.where(low | high, -v, v)
        path.append(pos)
    return torch.stack(path, 1)
