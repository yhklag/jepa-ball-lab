"""把像素运动转成几何约束。只使用已经看见的帧，逐局重新估计。"""
import torch

from lesson36 import centers
from physics import RADIUS, SIZE


def observe(images):
    """17 张画面。利用弹性碰撞前后各轴速率不变，识别反射和末帧速度。"""
    xy = centers(images)
    d = xy.diff(dim=1)
    speed = d.abs().median(1).values
    # 最后一帧内刚反弹，末两点相减会低估速率，甚至看反方向。
    short = d[:, -1].abs() < speed-.08
    vel = speed * torch.where(short, -d[:, -2], d[:, -1]).sign()
    dx = d[..., 0]
    before = torch.cat([dx[:, :1], dx[:, :-1]], 1)
    after = torch.cat([dx[:, 1:], dx[:, -1:]], 1)
    vx = speed[:, :1]*before.sign()
    # 相邻两步之间若含一次反射，墙面在 (起点+终点+入射速度)/2。
    line = (xy[:, :-1, 0]+xy[:, 1:, 0]+vx)*.5
    phase = (line-xy[:, :-1, 0])/torch.where(vx != 0, vx, 1.)
    y = xy[:, :-1, 1]+d[..., 1]*phase
    flip = ((before*after < 0) & (vx.abs() > .12) & (line > RADIUS+3) & (line < SIZE-RADIUS-3)
            & (before.abs() >= .5*vx.abs()) & (after.abs() >= .5*vx.abs()))
    # 反弹前后可标出相邻两个时刻，保留折返最明显的一步。
    quality = torch.where(flip, (1-(phase-.5).abs()).clamp_min(.01), 0.)
    best = quality.argmax(1, keepdim=True)
    return dict(pos=xy[:, -1], vel=vel, xy=xy, found=flip.any(1),
                x=line.gather(1, best)[:, 0], y=y.gather(1, best)[:, 0])


def infer(observations):
    """先验为跨场地中线的单块竖板。16 组分位点近似上下端点的条件分布。"""
    last = observations[-1]
    known = torch.stack([r["found"] for r in observations])
    count = known.sum(0)
    hits = torch.stack([r["y"] for r in observations])
    planes = torch.stack([r["x"] for r in observations])
    plane = (planes*known).sum(0)/count.clamp_min(1)
    # 未见反弹时保留横向的不确定性，不用场景编号选择先验。
    q = plane.new_tensor([.125, .375, .625, .875])
    a, b = torch.meshgrid(q, q, indexing="ij")
    prior = 10+12*((a.flatten()+b.flatten()+.125) % 1)
    x = torch.where(count[:, None] > 0, plane[:, None], prior[None])
    high = torch.where(known, hits+.1, 16.).amin(0).clamp(3, 16)
    low = torch.where(known, hits-.1, 16.).amax(0).clamp(16, 29)
    top, bottom = torch.full_like(x, 3.), torch.full_like(x, 29.)
    for r in observations:
        # 一次成功穿越排除覆盖该高度的假设。留出 0.1 格给图像读数误差。
        p = r["xy"][:, :-1]
        delta = r["xy"].diff(dim=1)
        dx = delta[:, None, :, 0]
        t = (x[..., None]-p[:, None, :, 0])/torch.where(dx != 0, dx, 1.)
        y = p[:, None, :, 1]+t*delta[:, None, :, 1]
        crossed = (dx.abs() > .08) & (t > 0) & (t <= 1)
        top = torch.maximum(top, torch.where(crossed & (y < 16), y-.1, 3.).amax(-1))
        bottom = torch.minimum(bottom, torch.where(crossed & (y >= 16), y+.1, 29.).amin(-1))
    top = torch.minimum(top, high[:, None])
    bottom = torch.maximum(bottom, low[:, None])
    upper = top + (high[:, None]-top)*a.flatten()
    lower = low[:, None] + (bottom-low[:, None])*b.flatten()
    return dict(pos=last["pos"], vel=last["vel"], known=count > 0,
                walls=torch.stack([x, upper, lower], -1),
                width=(high[:, None]-top+bottom-low[:, None]).mean(1),
                bounds=torch.stack([top.mean(1), high, low, bottom.mean(1)], 1))
