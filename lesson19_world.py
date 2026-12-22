"""第十九课出题器。随机选一个计时机制，所有复位试验共享它和开场。"""
import math

import torch

import lesson17_world as base
from lesson3 import generator
from lesson16_world import advance

LAST = 22
START = base.DECISION + 1


def scenes(n, seed):
    views, initial = base.scenes(n, generator(seed))
    # 选择与上课种子 2 的五帧锁定相容的独立计时随机流。
    rng = generator(9300018 + seed)
    kind = torch.randint(4, (n,), generator=rng)
    delay = torch.randint(1, 7, (n,), generator=rng)
    period = torch.randint(4, 9, (n,), generator=rng)
    frames = torch.where(kind == 3, period, torch.where(kind == 0, 0, delay))
    phase = torch.where(kind == 3, (torch.rand(n, generator=rng) * period).long(), 0)
    return views, (*initial[:4], kind, frames, phase)


def play(secret, commands):
    """按发令顺序把推力放入队列。锁住时球与自旋都暂停，解锁时一次释放积压。"""
    x, v, spin, drag, kind, frames, phase = (z[:, None] for z in secret)
    queue = torch.zeros(len(x), len(commands), LAST + 1, 2)
    issued = torch.arange(LAST + 1)
    delivery = torch.where(kind == 2, issued + frames, issued)
    delivery = torch.where(kind == 1, torch.maximum(delivery, START + frames), delivery)
    for t in commands.ne(0).any(dim=(0, 2)).nonzero().flatten():
        on_time = delivery[:, t] <= LAST
        queue[on_time, :, delivery[on_time, t]] += commands[:, t]
    path = [x.expand(-1, len(commands), -1)]
    for t in range(1, LAST + 1):
        hold = (kind == 1) & (t >= START) & (t < START + frames)
        force = queue[:, :, t]
        if t >= START:
            angle = 2 * math.pi * (t - START + phase) / frames.clamp_min(1)
            force[..., 1] += torch.where(kind == 3, .45 * angle.cos(), 0.)
        pos, speed, hit = advance(x, v + force, spin, drag)
        x = torch.where(hold[..., None], x, pos)
        v = torch.where(hold[..., None], v, speed)
        spin = torch.where(hold, spin, spin * .975 * torch.where(hit, -.7, 1.))
        path.append(x)
    return torch.stack(path, 2), delivery
