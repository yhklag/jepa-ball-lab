"""候选首推只看开场图。用成对假想挡板寻找能放大初速差的擦边动作。"""
import torch

from lesson5 import history
from lesson36 import centers
from lesson36_world import limit
from lesson41_sense import locate
from physics import CONTEXT, render


def opening(op):
    p, v, goal = op
    image, target = render(history(p, v)), render(goal)
    xy = locate(image)
    pos = xy[:, -1]
    vel = (xy[:, -1]-xy[:, 0])/(CONTEXT-1)
    return p, v, pos, vel, target, [], [], [], []


def proposals(pos, vel, target):
    """第一项保留原首推，第二项在独立采样的板位、长度和速度上设计测量。"""
    n = len(pos)
    near = torch.where(pos[:, 1] < 16, 10.25, 21.75)
    edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
    duration = (edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)
    old = limit(edge/duration-vel)
    # 在不同的时刻瞄准上下两个外沿。候选窗只用于选择推力方向，均在第0帧施力。
    t, side, margin = torch.cartesian_prod(
        torch.arange(8., 17.), torch.tensor([-1., 1.]), torch.linspace(-.8, .8, 13)).T
    aims = torch.stack([torch.full_like(t, 16.), 16+side*(6+.09*t+margin)], 1)
    actions = limit((aims-pos[:, None])/t[None, :, None]-vel[:, None])
    actions = torch.cat([old[:, None], actions], 1)
    speed = actions+vel[:, None]
    # 对这些动作，击中内板之前至多穿过一次板面。纵坐标按外墙镜像反射。
    u = torch.quasirandom.SobolEngine(6, scramble=True, seed=460).draw(192)
    x = 14+2*(3*u[:, 0]).floor()+.4*(u[:, 1]-.5)
    top, bottom = 9.4+1.2*u[:, 2], 21.4+1.2*u[:, 3]
    fast = .09+.035*u[:, 4]
    slow = (fast*(1-(22+8*u[:, 5])/80)).clamp(.062, .095)
    vx, vy = speed.unbind(-1)
    when = (x-pos[:, 0, None, None])/torch.where(vx != 0, vx, 1.)[..., None]
    valid = (when > 0) & (when <= 16) & (vx != 0)[..., None]
    y = pos[:, 1, None, None]+vy[..., None]*when.clamp(0, 16)
    y = torch.where(y < 1.6, 3.2-y, torch.where(y > 30.4, 60.8-y, y))

    def contact(s):
        h = y-when*s
        return (h >= top) & (h <= bottom) & valid

    fup, fdown, sup, sdown = [contact(s) for s in (-fast, fast, -slow, slow)]
    def rate(mask):
        return mask.float().mean(-1)
    split = .5*(rate(fup ^ sup)+rate(fdown ^ sdown))
    locate_fast = .5*(rate(fup)+rate(fdown))
    outside = .5*(rate(fup & ~sup)+rate(fdown & ~sdown))
    direction = rate(fup ^ fdown)
    local = split+.15*outside+.13*locate_fast+.06*direction
    selected = torch.stack([torch.zeros(n, dtype=torch.long), local[:, 1:].argmax(1)+1], 1)
    ix = torch.arange(n)[:, None], selected
    features = torch.stack([split, locate_fast, outside, direction, rate(valid), rate(contact(0)),
                            rate(fup), rate(fdown), rate(sup), rate(sdown), vx.abs()/2, vy.abs()/2,
                            actions.norm(dim=-1)/1.4], -1)[ix]
    context = torch.cat([pos/32, vel/2, centers(target)/32], 1)
    x = torch.cat([features, context[:, None].expand(-1, 2, -1)], -1)
    zero = torch.zeros(n, dtype=torch.long)
    steps = [dict(action=a, gain=b, at=zero, decided=0, stop=zero.bool())
             for a, b in zip(actions[ix].unbind(1), split[ix].unbind(1))]
    return x, steps
