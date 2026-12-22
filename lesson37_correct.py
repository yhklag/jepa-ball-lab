"""第三十七课的在线修正器。只接收已拍画面与当时的预测，保留局内估计，不更新网络。"""
import torch

from lesson6 import step
from lesson36 import centers
from lesson36_world import INTERVAL
from physics import RADIUS, SIZE

# 人给出的三种残差解释。参数、启用时刻和碰撞位置从观测中估计。
MODES = ("沿用原预测", "持续加速", "速度衰减", "疑似反射")
BAND = 6.  # 对碰撞点上下各六格做局部外推，单次碰撞并不能测出真实端点。


def inspect(images, nominal, previous=None):
    """比较刚结束的十六帧。固定门槛要求预测失准且相机录到一致的异常运动。"""
    xy = centers(images)
    error = (nominal-xy[:, 1:]).norm(dim=-1).mean(1)
    velocity = xy.diff(dim=1)
    # 两段相邻四帧位移。匀加速时两段相差 16a，速度衰减时第二段约为第一段的 r^4 倍。
    travel = xy[:, 4:]-xy[:, :-4]
    x, y = travel[:, :-4], travel[:, 4:]
    smooth = velocity.diff(dim=1).abs().unfold(1, 7, 1).amax(-1) < .30
    count = smooth.sum(1).clamp_min(1)
    scale = (x*y*smooth).sum((1, 2))/(x.square()*smooth).sum((1, 2)).clamp_min(1e-6)
    shift = ((y-x)*smooth).sum(1)/count
    accel = torch.where(count >= 3, shift/16, 0.).clamp(-.15, .15)
    loss_a = ((y-x-shift[:, None]).square()*smooth).sum((1, 2))
    loss_r = ((y-x*scale[:, None, None]).square()*smooth).sum((1, 2))
    fade = (scale > .4) & (scale < .93) & (loss_r < loss_a) & (smooth.sum((1, 2)) >= 6)
    force = accel.norm(dim=1) > .012
    # 找内部的水平速度翻转。用反射前后的两条直线估计竖直反射面，排除外墙。
    a, b = velocity[:, :-3], velocity[:, 3:]
    plane = .5*(xy[:, 1:-3, 0]+xy[:, 3:-1, 0]+a[..., 0]-b[..., 0])
    flip = ((a[..., 0]*b[..., 0] < 0) & ((a[..., 0]+b[..., 0]).abs() < .10)
            & ((a[..., 1]-b[..., 1]).abs() < .10) & (a[..., 0].abs() > .15)
            & (plane > RADIUS+1) & (plane < SIZE-RADIUS-1))
    ix = (flip*a[..., 0].abs()).argmax(1)
    row = torch.arange(len(xy), device=xy.device)
    contact = torch.stack([plane[row, ix], xy[row, ix+2, 1]], 1)
    kind = torch.where(flip.any(1), 3, torch.where(fade, 2, force.long()))
    kind = torch.where(error > .5, kind, 0)
    alarm = kind > 0
    # 后一段平稳不能推翻刚才已经看到的反射。无新证据时沿用本局已有估计。
    params = torch.where((kind == 3)[:, None], contact,
                         torch.where((kind == 2)[:, None], scale.clamp(.4, 1)[:, None].pow(.25), accel))
    if previous is not None:
        params = torch.where(alarm[:, None], params, previous["params"])
        kind = torch.where(alarm, kind, previous["kind"])
    return dict(kind=kind, params=params, alarm=alarm, error=error)


def correct(nominal, images, actions, belief):
    """同一相机状态下，估计动力学与匀速反弹之间的位移差加回网络预测。"""
    xy = centers(images)
    pos = xy[:, -1:, :].expand_as(actions)
    vel = xy[:, -1:, :]-xy[:, -2:-1, :]+actions
    free, speed = pos, vel
    mode = belief["kind"][:, None, None]
    param = belief["params"][:, None]
    acceleration = torch.where(mode == 1, param, 0.)
    friction = torch.where(mode == 2, param, 1.)
    delta = []
    for _ in range(INTERVAL):
        free, speed = step(free, speed)
        vel = vel*friction+acceleration
        # 传入的是拍到的碰撞位置，未知板高只用局部假设。
        vx = vel[..., :1]
        moment = (param[..., :1]-pos[..., :1])/torch.where(vx == 0, 1., vx)
        offset = pos[..., 1:]+moment*vel[..., 1:]-param[..., 1:]
        bounce = (mode == 3) & (vx != 0) & (moment > 0) & (moment <= 1) & (offset.abs() <= BAND)
        pos = torch.cat([torch.where(bounce, 2*param[..., :1]-pos[..., :1], pos[..., :1]), pos[..., 1:]], -1)
        vel = torch.cat([torch.where(bounce, -vx, vx), vel[..., 1:]], -1)
        pos, vel = step(pos, vel)
        delta.append(pos-free)
    revised = nominal + torch.stack(delta, 2)
    return torch.where((mode > 0)[..., None], revised.clamp(RADIUS, SIZE-RADIUS), nominal)
