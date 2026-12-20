"""无重力的小球，位置以像素计，左上为原点，x 向右、y 向下。"""

import torch

SIZE = 32
RADIUS = 1.6
CONTEXT = 4
FUTURE = 12


def rollout(start, velocity, steps):
    """从初始球心和速度 [批量, 2] 算出轨迹，包含第 0 帧。"""
    t = torch.arange(steps, device=start.device, dtype=start.dtype)[None, :, None]
    # 球心在 [RADIUS, SIZE - RADIUS] 之间。先让球沿直线走，
    # 再像折尺一样把越界部分折回去，横向、纵向分别处理。
    span = SIZE - 2 * RADIUS
    line = start[:, None] - RADIUS + velocity[:, None] * t
    phase = line.remainder(2 * span)
    return RADIUS + torch.minimum(phase, 2 * span - phase)


def sample(n, generator, fast=False):
    """采样 n 段独立轨迹 [n, 16, 2]。快速组专门测试没学过的球速。"""
    u = torch.rand(n, 4, generator=generator, device=generator.device, dtype=torch.float32)
    start = RADIUS + u[:, :2] * (SIZE - 2 * RADIUS)
    angle = u[:, 2] * (2 * torch.pi)
    low, high = (2.6, 3.4) if fast else (0.75, 2.0)
    speed = low + u[:, 3:] * (high - low)
    velocity = speed * torch.stack((angle.cos(), angle.sin()), dim=-1)
    return rollout(start, velocity, CONTEXT + FUTURE)


def render(xy):
    """把球心 [..., 2] 画成灰度图 [..., 32, 32]，像素中心落在半整数上。"""
    centers = torch.arange(SIZE, device=xy.device, dtype=torch.float32) + 0.5
    x, y = xy.float().unbind(dim=-1)
    dx2 = (centers - x[..., None]).square()
    dy2 = (centers - y[..., None]).square()
    distance = (dx2[..., None, :] + dy2[..., :, None]).sqrt()
    # 用一像素宽的灰色过渡带保留亚像素运动。
    return (RADIUS + 0.5 - distance).clamp_(0, 1)


def baseline(xy):
    """已知反弹规则的对照。若最后两帧之间撞了墙，估计速度会有偏差。"""
    seen = xy[:, :CONTEXT]
    velocity = seen[:, -1] - seen[:, -2]
    return rollout(seen[:, -1], velocity, FUTURE + 1)[:, 1:]
