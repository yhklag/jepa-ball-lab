"""第二十课出题器。只交出视频和已发出的动作，计时参数留在模拟器。"""
import math

import torch

from lesson3 import generator
from lesson16_world import advance, unit

STEPS = 32
GROUPS = {"id": "熟悉规律", "delay": "延迟 7～8 帧", "period": "周期 9～10 帧",
          "lock": "锁定 7～8 帧", "echo": "新机制 · 两段回声"}


def scenes(n, seed, group="id", pair_delay=None, varied=False):
    """动作 t 在看到画面 t 后发出。配对实验只改变一条旧指令的方向。"""
    rng = generator(seed)
    x = 8 + 16 * torch.rand(n, 2, generator=rng)
    v = unit(2 * math.pi * torch.rand(n, generator=rng))
    angle = torch.rand(n, STEPS, generator=rng) * (2 * math.pi)
    pushed = torch.rand(n, STEPS, generator=rng) < .32
    actions = unit(angle) * pushed[..., None] * 1.35
    if varied:
        # 第二十一课对照。独立随机流只改变力度，保留开场、动作时刻、方向和环境。
        actions *= .5 * torch.randint(1, 4, (n, STEPS, 1), generator=generator(seed + 21000000))
    # 0 即时，1 延迟，2 周期，3 锁定，4 回声。增加延迟题，确保能见到足够的旧指令。
    kind = torch.tensor([0, 1, 1, 1, 1, 2, 2, 3])[torch.randint(8, (n,), generator=rng)]
    lag = torch.randint(1, 6, (n,), generator=rng)
    period = torch.randint(4, 8, (n,), generator=rng)
    phase = torch.rand(n, generator=rng) * (2 * math.pi)
    start = torch.randint(6, 23, (n,), generator=rng)
    if pair_delay is not None:
        kind.fill_(1)
        lag.fill_(pair_delay)
        at = STEPS - 1 - pair_delay
        actions[:, at:] = 0
        actions[:, at] = 1.35 * unit(angle[:, at])
        actions = actions.repeat(2, 1, 1)
        actions[n:, at] *= -1
        x, v = x.repeat(2, 1), v.repeat(2, 1)
        kind, lag, period, phase, start = (a.repeat(2) for a in (kind, lag, period, phase, start))
    elif group != "id":
        kind.fill_({"delay": 1, "period": 2, "lock": 3, "echo": 4}[group])
        lag = torch.randint(7, 9, (n,), generator=rng)
        period = torch.randint(9, 11, (n,), generator=rng)

    path = [x]
    batch = torch.arange(len(x))
    drag = torch.full_like(phase, .12)
    spin = torch.zeros_like(phase)
    pending = torch.zeros_like(v)
    for t in range(STEPS):
        impulse = actions[:, t].clone()
        past = actions[batch, (t - lag).clamp_min(0)] * (t >= lag)[:, None]
        impulse = torch.where((kind == 1)[:, None], past, impulse)
        wave = .55 * (2 * math.pi * t / period + phase).cos()
        impulse[:, 1] += (kind == 2) * wave
        echo = .5 * (actions[:, t] + (actions[:, t - 4] if t >= 4 else 0.))
        impulse = torch.where((kind == 4)[:, None], echo, impulse)
        hold = ((kind == 3) & (start <= t) & (t < start + lag))[:, None]
        impulse += pending
        pending = torch.where(hold, impulse, 0.)
        pos, speed, _ = advance(x, v + impulse, spin, drag)
        x, v = torch.where(hold, x, pos), torch.where(hold, v, speed)
        path.append(x)
    return torch.stack(path, 1), actions
