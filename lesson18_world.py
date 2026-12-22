"""第十八课出题器。同一开场反复复位，只向推断端提供选中动作的相机读数。"""
import torch

import lesson17_world as base
from lesson3 import generator


def scenes(n, seed):
    visible, secret = base.scenes(n, generator(seed))
    rng = generator(8500000 + seed)
    # 旧三类合计 1/2，另两类各 1/4。新事件从第 3 帧末开始。
    mode = torch.randint(4, (n,), generator=rng)
    force = (.18 + .24 * torch.rand(n, generator=rng)) * torch.where(
        torch.rand(n, generator=rng) < .5, -1., 1.)
    kind, when, value = secret[4:]
    kind = torch.where(mode < 2, mode + 3, kind)
    when = torch.where(mode < 2, 3, when)
    value = torch.where(mode == 0, force, torch.where(mode == 1, 5., value))
    return visible, (*secret[:4], kind, when, value)


def play(secret, pushes):
    """侧风每帧给竖直速度加一个常量。锁定让运动和推力的执行都推迟五帧。"""
    kind, _, value = secret[4:]
    wind = torch.stack((torch.zeros_like(value), torch.where(kind == 3, value, 0.)), -1)
    paths = base.play(secret, pushes, wind[:, None])
    d = base.DECISION
    locked = kind == 4
    delayed = (torch.arange(d + 1, base.LAST + 1) - 5).clamp_min(d)
    paths[locked, :, d + 1:] = paths[locked][:, :, delayed]
    return paths
