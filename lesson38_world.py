"""第三十八课。竖直挡板对球心反射。裁判只在动作确定后才接入真实几何。"""
import torch

from lesson3 import generator
from lesson6 import step
from lesson36_world import INTERVAL, scene


def exam(n, seed, random_wall, device):
    opening = tuple(z.to(device) for z in scene(n, seed, 4))
    if random_wall:
        u = torch.rand(n, 3, generator=generator(38000000+seed))
        wall = torch.stack([12+8*u[:, 0], 4+10*u[:, 1], 18+10*u[:, 2]], 1)
    else:
        wall = torch.tensor([[16., 9., 23.]]).expand(n, -1)
    return opening, wall.to(device)


def move(pos, velocity, wall):
    """支持一批实际执行或多组假设推演。穿越发生在帧内，按穿越高度判断。"""
    x, top, bottom = wall.unbind(-1)
    track = []
    reflected = None
    for _ in range(INTERVAL):
        vx = velocity[..., 0]
        t = (x-pos[..., 0])/torch.where(vx == 0, 1., vx)
        y = pos[..., 1]+t*velocity[..., 1]
        hit = (vx != 0) & (t > 0) & (t <= 1) & (y >= top) & (y <= bottom)
        reflected = hit if reflected is None else reflected | hit
        p = torch.stack((torch.where(hit, 2*x-pos[..., 0], pos[..., 0]), pos[..., 1].expand_as(hit)), -1)
        v = torch.stack((torch.where(hit, -vx, vx), velocity[..., 1].expand_as(hit)), -1)
        pos, velocity = step(p, v)
        track.append(pos)
    return torch.stack(track, -2), velocity, reflected
