"""第 41 课。用球的灰度画面反推相遇时刻，对候选端点做一致性检验。"""
from functools import lru_cache

import torch

from lesson6 import step
from lesson36 import centers
from lesson40_world import offset
from physics import SIZE, RADIUS


def locate(images):
    """先取质心，再用灰度过渡带的半径修正亚像素偏差。"""
    xy = centers(images)
    grid = torch.arange(SIZE)+.5
    mask = (images > .001) & (images < .999)
    for _ in range(2):
        dx = xy[..., :1, None]-grid
        dy = xy[..., 1:, None]-grid[:, None]
        dist = (dx**2+dy**2).sqrt().clamp_min(.01)
        x, y = mask*dx/dist, mask*dy/dist
        err = RADIUS+.5-images-dist
        def dot(a, b):
            return (a*b).sum((-2, -1))
        xx, yy, cross = dot(x, x), dot(y, y), dot(x, y)
        a, b = dot(x, err), dot(y, err)
        det = xx*yy-cross**2
        update = torch.stack([a*yy-b*cross, b*xx-a*cross], -1)
        xy = xy+update/det.clamp_min(.01)[..., None]
    return xy


def measure(p, v, images, action, delay):
    """由自由运动残差读出反弹。使用已知外墙，不接收内板参数和裁判碰撞信号。"""
    trace = []
    for i, point in enumerate(locate(images).unbind(1)):
        v = v+action*(delay == i)[:, None]
        expected, after = step(p, v)
        hit = (expected[:, 0]-point[:, 0]).abs() > .001
        trace.append(torch.cat([p, v, point[:, :1], hit[:, None].float()], 1))
        after[:, 0] = torch.where(hit, -v[:, 0], after[:, 0])
        p, v = point, after
    return p, v, torch.stack(trace, 1)


@lru_cache(maxsize=1)
def library():
    """分层采样。各族的方向、速度、板长与转折点对观察者未知。"""
    z = torch.quasirandom.SobolEngine(6, scramble=True, seed=410).draw(768)
    a, b, d, s, t, span = z.unbind(1)
    sign = torch.where(d < .5, -1., 1.)
    zeros = a*0
    rows = []
    for k in range(5):
        speed = (zeros, -.062-.033*s, .062+.033*s, sign*(.215+.09*s), sign*(.09+.035*s))[k]
        if k in (1, 2):
            # 匀速候选中混入四分之一近速对照分布，未读取本局的速度。
            u = (.09+.035*s)*(1-(22+8*span)/80)
            speed = torch.where(d < .25, (2*k-3)*u.clamp(.062, .095), speed)
        first = 18+4*t if k == 3 else 17+10*t
        last = 2*first+17+4*span if k == 3 else first+22+8*span
        rows.append(torch.stack([zeros, 9.4+1.2*a, 21.4+1.2*b, speed, first, last,
                                 zeros+(2 if k == 3 else int(k == 4))], 1))
    return torch.stack(rows)


def infer(trace, joint):
    """遇到板所在的竖线时，穿过也是证据。首撞后利用估出的板位重新定位早先的穿越。"""
    n = len(trace)
    px, py, vx, vy, end, hit = trace.unbind(-1)
    found = hit.bool().any(1)
    x = ((px+vx+end)*hit).sum(1)/(2*hit.sum(1).clamp_min(1))
    options = torch.tensor([14., 16., 18.]).expand(n, -1)
    locations = torch.where(found[:, None], x[:, None], options)
    dt = (locations[:, :, None]-px[:, None])/torch.where(vx == 0, 1., vx)[:, None]
    cross = ((dt > 0) & (dt <= 1) & (vx[:, None] != 0)) | hit.bool()[:, None]
    # 帧末恰好到达板面时，要到下一帧才能分辨穿过或反弹。
    crossing_end = (px+vx)[:, None]-locations[:, :, None]
    cross &= hit.bool()[:, None] | (crossing_end.abs() > .0005)
    counts = cross.sum(-1)
    # 压缩成长短不一的过线事件列表，只在这些时刻需要检验内板。
    take = cross.int().argsort(dim=-1, descending=True, stable=True)[:, :, :int(counts.max())]
    def events(table):
        return table.expand_as(dt).gather(2, take)
    time = events(dt)+take
    height = events(py[:, None]+dt*vy[:, None])
    reflected = events(hit[:, None]).bool()
    valid = events(cross)
    base = library()
    logp = trace.new_zeros((n, 3, *base.shape[:2]))
    marginal = trace.new_zeros((n, 3, 5))
    for j in range(take.size(2)):
        y = height[:, :, j, None, None]-offset(base, time[:, :, j, None, None])
        margin = torch.minimum(y-base[..., 1], base[..., 2]-y)
        match = torch.where(reflected[:, :, j, None, None], margin, -margin)
        likelihood = (.0001+.9998*torch.sigmoid(match/.018))
        likelihood = torch.where(valid[:, :, j, None, None], likelihood, 1.)
        if joint:
            logp += likelihood.log()
        else:
            marginal += likelihood.mean(-1).log()
            logp = torch.where(valid[:, :, j, None, None], likelihood.log(), logp)
    if not joint:
        # 每次相遇单独对参数求平均，只保留类别证据和最近一次测量的参数偏好。
        logp += (marginal-logp.exp().mean(-1).log())[..., None]
    # 静止、匀速、往复、停顿各占四分之一，匀速再平分给两个方向。
    logp += trace.new_tensor([1., .5, .5, 1., 1.]).log()[:, None]
    weight = logp.flatten(1).softmax(1).view_as(logp)
    prob = weight.sum((1, 3))
    return dict(prob=prob, weights=weight, x=locations, encounters=counts[:, 0], located=found)


def draw(state, mask, count):
    """从指定类别的条件分布按分位点取样。"""
    weights = state["weights"]*mask[:, None, :, None]
    flat = weights.reshape(len(mask), -1)
    cdf = flat.cumsum(1)
    q = (torch.arange(count)+.5)/count
    idx = torch.searchsorted(cdf, (q*cdf[:, -1:]).contiguous()).clamp_max(flat.size(1)-1)
    base = library().flatten(0, 1)
    walls = base[idx % len(base)]
    walls[..., 0] = state["x"].gather(1, idx//len(base))
    return walls, idx//library().size(1) % 5
