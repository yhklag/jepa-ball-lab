"""第二十三课。同一段影片，不同的发令历史。最后一推在第31帧结束时均未显效。"""
import math

import torch

from lesson3 import generator
from lesson16_world import advance, unit
from lesson21_world import LAST, pushes

ENVS = ("即时", "固定", "随机")
AGES = (0, 2, 5)
CALIBRATION = (5, 11, 17, 23)
STEPS = 6
# 六种可行状态。即时推力只能在当前发令，随机推力的最短延迟是三帧。
# 列为环境和已等帧数的类别。后者通过 AGES 还原。
STATES = ((0, 0), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1))
PAIRS = ((2, 3), (3, 2), (1, 2), (2, 1), (4, 5), (5, 4),
         (0, 1), (1, 0), (1, 4), (4, 1), (2, 5), (5, 2))
ACTIONS = torch.cartesian_prod(torch.arange(8), torch.arange(3))


def task_name(src, dst):
    (env, age), (other, wait) = STATES[src], STATES[dst]
    if env == other:
        return f"{ENVS[env]} · 等 {AGES[age]} → {AGES[wait]}"
    return f"等 {AGES[age]} · {ENVS[env]} → {ENVS[other]}"


def openings(n, seed):
    """四次试推的物理时刻和力度完全相同，只有发令记录随环境改变。"""
    rng = generator(seed)
    x = 8 + 16 * torch.rand(n, 2, generator=rng)
    v = unit(2 * math.pi * torch.rand(n, generator=rng))
    kicks = 1.35 * unit(2 * math.pi * torch.rand(n, 4, generator=rng))
    times = torch.tensor(CALIBRATION).expand(n, -1)
    jitter = 3 + 2 * torch.randint(2, (n, 4), generator=generator(seed + 23000000))
    issued = torch.stack([times, times - 5, times - jitter], 1)
    film = [x]
    for t in range(LAST):
        if t in CALIBRATION:
            v = v + kicks[:, CALIBRATION.index(t)]
        x, v, _ = advance(x, v, torch.zeros(n), torch.full((n,), .12))
        film.append(x)
    return torch.stack(film, 1), v, issued, kicks


def records(opening, state, rows, actions):
    """仅返回已经发过的动作。每一行独立选择一个开场和一次末推。"""
    _, _, issued, kicks = opening
    env, age = STATES[state]
    cmd = torch.zeros(len(rows), LAST + 1, 2)
    cmd[torch.arange(len(rows))[:, None], issued[rows, env]] = kicks[rows]
    cmd[:, LAST - AGES[age]] = pushes(*ACTIONS[actions].T)
    return cmd


def physical(opening, state, rows, actions):
    """枚举末推所有可能结果。确定环境复制两份以便统一等权评分。"""
    film, velocity, _, _ = opening
    env, age = STATES[state]
    lag = torch.tensor(((0, 0), (5, 5), (3, 5))[env])
    x, v = film[rows, -1, None], velocity[rows, None]
    force = pushes(*ACTIONS[actions].T)[:, None]
    spin = torch.zeros(len(rows), 2)
    track = []
    for step in range(STEPS):
        impulse = force * (step + AGES[age] == lag)[:, None]
        x, v, _ = advance(x, v + impulse, spin, torch.full_like(spin, .12))
        track.append(x)
    return torch.stack(track, 2)
