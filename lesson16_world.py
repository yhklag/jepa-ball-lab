"""第十六课出题器。图像中没有自旋、阻力、墙面标记或突变时刻。"""
import math

import torch

from physics import RADIUS, SIZE

STEPS = 40


def advance(x, v, spin, drag):
    a = spin * math.radians(8.)
    u, w = v.unbind(-1)
    v = torch.stack((u * a.cos() - w * a.sin(), w * a.cos() + u * a.sin()), -1)
    v = v * (1 - drag[..., None])
    free = x + v
    edge = free.clamp(RADIUS, SIZE - RADIUS)
    hit = free != edge
    return 2 * edge - free, torch.where(hit, -v, v), hit.any(-1)


def unit(angle):
    return torch.stack((angle.cos(), angle.sin()), -1)


def calibration(n, rng, mode="both"):
    """每组八次试射维持同一对状态，换方向、换力度再拍一段独立目标视频。"""
    spin = 2.4 * torch.rand(n, generator=rng) - 1.2 if mode in ("both", "spin") else torch.zeros(n)
    drag = .14 * torch.rand(n, generator=rng) if mode in ("both", "drag") else torch.full((n,), .07)
    actions = 2.6 * unit(torch.arange(8) * math.pi / 4)
    panel = advance(torch.full_like(actions, SIZE / 2), actions, spin[:, None], drag[:, None])[0]
    speed = unit(2 * math.pi * torch.rand(n, generator=rng)) * (1 + torch.rand(n, 1, generator=rng))
    x, v = torch.full_like(speed, SIZE / 2), speed
    future = []
    for _ in range(6):
        x, v, _ = advance(x, v, spin, drag)
        spin = spin * .975
        future.append(x)
    return actions, panel, speed, torch.stack(future, 1)


def scenes(n, rng):
    def rand():
        return torch.rand(n, generator=rng)

    x = 10 + 12 * torch.rand(n, 2, generator=rng)
    v = unit(2 * math.pi * rand()) * (1.1 + .75 * rand()[:, None])
    spin = (.75 + .45 * rand()) * torch.where(rand() < .5, -1., 1.)
    low, high = .012 + .022 * rand(), .101 + .035 * rand()
    rough = rand() < .5
    drag = torch.where(rough, high, low)
    reverse = torch.randint(14, 20, (n,), generator=rng)
    change = torch.randint(24, 29, (n,), generator=rng)
    push = torch.zeros(n, STEPS + 1, 2)
    for t in (8, 21, 32):
        push[:, t] = 1.35 * unit(2 * math.pi * rand())
    paths, spins, drags = [x], [spin], [drag]
    hits = [torch.zeros(n, dtype=torch.bool)]
    initial = v
    for t in range(1, STEPS + 1):
        impulse = push[:, t]
        if t > 1:
            spin = spin * .975 * torch.where(hits[-1], -.7, 1.)
        cross = v[:, 0] * impulse[:, 1] - v[:, 1] * impulse[:, 0]
        spin = (spin + .16 * cross).clamp(-1.4, 1.4)
        spin = torch.where(t == reverse, -spin.sign() * (.85 + .45 * spin.abs()).clamp_max(1.4), spin)
        drag = torch.where(t == change, torch.where(rough, low, high), drag)
        x, v, hit = advance(x, v + impulse, spin, drag)
        paths.append(x)
        spins.append(spin)
        drags.append(drag)
        hits.append(hit)
    return dict(path=torch.stack(paths, 1), velocity=initial, push=push, spin=torch.stack(spins, 1),
                drag=torch.stack(drags, 1), hit=torch.stack(hits, 1), reverse=reverse, change=change)
