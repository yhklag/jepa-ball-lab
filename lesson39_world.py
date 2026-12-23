"""第三十九课裁判。球心与至多两条线段相交，裁判和候选推演共用相同的几何约定。"""
import torch

from lesson6 import step
from lesson36_world import INTERVAL


def move(pos, velocity, wall, start):
    """从绝对帧 start 起走 16 帧。每段为 [x, 上端, 下端, 斜率, 纵向漂移]。

    横坐标随高度 y 变为 x + 斜率 * (y - 16)。竖板允许沿自身移动，
    上端大于下端表示此段不存在。场地和速度限制使每帧至多撞一块内板。
    """
    x, top, bottom, slope, drift = wall.unbind(-1)
    track = []
    bounced = None
    for frame in range(start, start+INTERVAL):
        px, py = pos.unbind(-1)
        vx, vy = velocity.unbind(-1)
        dx = (x-px[..., None])+slope*(py[..., None]-16)
        dv = vx[..., None]-slope*vy[..., None]
        t = dx/torch.where(dv == 0, 1., dv)
        y = py[..., None]+t*vy[..., None]
        shift = drift*(frame+t)
        valid = ((dv != 0) & (t > 0) & (t <= 1) & (top <= bottom)
                 & (y >= top+shift) & (y <= bottom+shift))
        hit = valid[..., 0] | valid[..., 1]
        bounced = hit if bounced is None else bounced | hit
        second = valid[..., 1] & (~valid[..., 0] | (t[..., 1] < t[..., 0]))

        def selected(z):
            return torch.where(second, z[..., 1], z[..., 0])

        # 将帧首位置和速度沿法向 (1, -s) 镜像，再走一整帧，等价于在交点反弹。
        s = selected(slope)
        factor = 2/(1+s*s)
        dp, change = factor*selected(dx), factor*selected(dv)
        rx = torch.where(s == 0, 2*selected(x)-px, px+dp)
        rv = torch.where(s == 0, -vx, vx-change)
        p = torch.stack((torch.where(hit, rx, px), torch.where(hit, py-s*dp, py)), -1)
        v = torch.stack((torch.where(hit, rv, vx), torch.where(hit, vy+s*change, vy)), -1)
        pos, velocity = step(p, v)
        track.append(pos)
    return torch.stack(track, -2), velocity, bounced
