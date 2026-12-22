"""第二十五课的出题端。真实概率、抽签、变点和模拟器状态不交给控制器。"""
import torch

from lesson3 import generator
from lesson16_world import advance
from lesson21_world import pushes
from lesson23_world import ACTIONS, openings

STEPS, ROUNDS = 12, 112
SCENARIOS = ("稳定对照", "概率渐变", "突然切换", "新延迟")
SIGMA = .26


def schedule(n, seed):
    rng = generator(seed + 25000000)
    first = torch.randint(25, 37, (n,), generator=rng)
    second = torch.randint(65, 77, (n,), generator=rng)
    t = torch.arange(1, ROUNDS + 1)
    p = torch.zeros(len(SCENARIOS), n, ROUNDS, STEPS)
    p[..., 3] = .5
    p[..., 5] = .5
    # 用一批相同的旧环境作对照。渐变从第一步就有微小偏移。
    progress = ((t - first[:, None] + 1) / 48).clamp(0, 1)
    p[1, :, :, 3] += .4 * progress
    p[1, :, :, 5] -= .4 * progress
    p[2, :, :, 3] = .5 * (t >= first[:, None])
    p[2, :, :, 5] = 1 - p[2, :, :, 3]
    p[3, :, :, 9] = .4 * (t >= second[:, None])
    p[3, :, :, 7] = .5 * (t >= first[:, None]) * (1 - p[3, :, :, 9])
    for lag in (3, 5):
        p[3, :, :, lag] = .5 * (1 - p[3, :, :, 7] - p[3, :, :, 9])
    u = torch.rand(n, ROUNDS, 1, generator=rng)
    lag = (u >= p.cumsum(-1)).sum(-1).clamp_max(STEPS - 1)
    # 各策略、各情景使用同开场、同试次的均匀抽签、摄像噪声和随机动作。
    noise = SIGMA * torch.randn(n, ROUNDS, STEPS, 2, generator=rng)
    random = torch.randint(len(ACTIONS), (n, ROUNDS), generator=rng)
    return p, lag, noise, random, first, second


def simulate(start, speed, force, lag):
    """动作在第31帧发出。响应首次可见于第 32 + lag 帧。"""
    x, v = start, speed
    spin = torch.zeros_like(lag, dtype=x.dtype)
    drag = torch.full_like(spin, .12)
    path = []
    for t in range(STEPS):
        x, v, _ = advance(x, v + force * (lag == t)[..., None], spin, drag)
        path.append(x)
    return torch.stack(path, -2)


def environment(n, seed, device):
    film, speed, _, _ = openings(n, seed)
    tape = tuple(z.to(device) for z in schedule(n, seed))
    return film.to(device), speed.to(device), pushes(*ACTIONS.T).to(device), tape
