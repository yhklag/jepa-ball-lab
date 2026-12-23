"""第四十课。沿竖板自身方向移动，只有端点在变，球速不携带板速标签。"""
import torch

from lesson3 import generator
from lesson6 import step
from lesson36_world import scene

WORLDS = ("静止", "匀速向上", "匀速向下", "往复", "中途停顿")
HORIZON = 80


def exam(n, seed, world):
    """同种子五种世界共享开场和板的初始几何。时刻与速度用连续扰动，和候选错开。"""
    op = scene(n, seed, 4)
    z = torch.rand(n, 8, generator=generator(40000000+seed))
    x = 14+2*(z[:, 0]*3).floor()+.4*(z[:, 1]-.5)
    top = 10+1.2*(z[:, 2]-.5)
    bottom = 22+1.2*(z[:, 3]-.5)
    sign = torch.where(z[:, 4] < .5, -1., 1.)
    speed = torch.zeros(n)
    t1, t2, change = [torch.full_like(speed, val) for val in (81., 81., 0.)]
    if world in (1, 2):
        speed = (2*world-3)*(.062+.033*z[:, 5])
    elif world == 3:
        # 斜率符号两次反向，首段和末段同向。
        speed = sign*(.215+.090*z[:, 5])
        t1 = 18+4*z[:, 6]
        t2 = 2*t1+17+4*z[:, 7]
        change += 2
    elif world == 4:
        speed = sign*(.09+.035*z[:, 5])
        t1 = 17+10*z[:, 6]
        t2 = t1+22+8*z[:, 7]
        change += 1
    return op, torch.stack([x, top, bottom, speed, t1, t2, change], 1)


def offset(wall, time):
    """在两个转折点间，斜率倍率为 1、0 或 -1。"""
    v, a, b, change = wall[..., 3:].unbind(-1)
    return v*(time-change*((time-a).relu()-(time-b).relu()))


def curves(wall):
    time = torch.arange(HORIZON+1, device=wall.device)
    shift = offset(wall[..., None, :], time)
    return torch.stack([wall[..., :1].expand_as(shift), wall[..., 1:2]+shift, wall[..., 2:3]+shift], -1)


def move(p, v, wall, start, count, action, delay):
    """从 start 出发，delay 帧后施加一次冲量。碰撞在帧内插值时刻判定。"""
    x, top, bottom = wall[..., :3].unbind(-1)
    points, hits = [], []
    for i in range(count):
        v = v+action*(delay == i)[..., None]
        vx = v[..., 0]
        dt = (x-p[..., 0])/torch.where(vx == 0, 1., vx)
        y = p[..., 1]+dt*v[..., 1]
        dy = offset(wall, start+i+dt)
        hit = (vx != 0) & (dt > 0) & (dt <= 1) & (y >= top+dy) & (y <= bottom+dy)
        p = torch.stack([torch.where(hit, 2*x-p[..., 0], p[..., 0]), p[..., 1].expand_as(hit)], -1)
        v = torch.stack([torch.where(hit, -vx, vx), v[..., 1].expand_as(hit)], -1)
        p, v = step(p, v)
        points.append(p)
        hits.append(hit)
    return torch.stack(points, -2), v, torch.stack(hits, -1)
