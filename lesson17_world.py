"""第十七课出题器。每个开场只抽一次隐事件，所有动作共用这次抽签。"""
import math

import torch

from lesson5 import history
from lesson16_world import advance, unit
from physics import SIZE, render

SCREEN = (10, 22)
DECISION, LAST = 3, 14


def scenes(n, rng):
    def rand():
        return torch.rand(n, generator=rng)

    x = torch.stack((torch.full((n,), 9.), 14 + 4 * rand()), -1)
    v = torch.stack((1.50 + .4 * rand(), .44 * rand() - .22), -1)
    spin = (.42 + .64 * rand()) * torch.where(rand() < .5, -1., 1.)
    drag = .025 + .025 * rand()
    actions = 2.6 * unit(torch.arange(8) * math.pi / 4)
    panel = advance(torch.full_like(actions, SIZE / 2), actions, spin[:, None], drag[:, None])[0]
    visible = (render(history(x, v)), actions, render(panel))
    kind = torch.randint(3, (n,), generator=rng)
    when = torch.randint(2, 4, (n,), generator=rng)
    angle = (10 + 56 * rand()) * torch.where(rand() < .5, -1., 1.)
    value = torch.where(kind == 0, angle, torch.where(kind == 1, .75 + .5 * rand(), .045 + .065 * rand()))
    return visible, (x, v, spin, drag, kind, when, value)


def event(v, spin, drag, kind, value, now):
    """给定假设参数的干预规则。碰撞用暗挡板法线角，自旋用反向倍率，阻力用增量。"""
    normal = unit(torch.deg2rad(value))
    bounce = .94 * (v - 2 * (v * normal).sum(-1, keepdim=True) * normal)
    v = torch.where((now & (kind == 0))[..., None], bounce, v)
    spin = torch.where(now & (kind == 1), -spin * value, spin)
    drag = torch.where(now & (kind == 2), drag + value, drag)
    return v, spin, drag


def hidden(x):
    return (x >= SCREEN[0]) & (x <= SCREEN[1])


def play(secret, pushes, wind=None):
    """在第 2 或 3 帧末触发事件。第 3 帧后沿球心推，额外冲量不改变自旋。"""
    x, v, spin, drag, kind, when, value = (a[:, None] for a in secret)
    path = [x.expand(-1, len(pushes), -1)]
    for t in range(1, LAST + 1):
        if t == DECISION + 1:
            v = v + pushes
        if wind is not None and t > DECISION:
            v = v + wind
        x, v, hit = advance(x, v, spin, drag)
        path.append(x.expand_as(path[0]))
        spin = spin * .975 * torch.where(hit, -.7, 1.)
        if t in (2, 3):
            v, spin, drag = event(v, spin, drag, kind, value, when == t)
    path = torch.stack(path, 2)
    if not hidden(path[:, :, 1:DECISION + 1, 0]).all():
        raise ValueError("决策前小球已经露面")
    return path
