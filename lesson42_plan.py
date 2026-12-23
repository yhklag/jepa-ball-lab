"""第 42 课。在每个候选世界里推演能否排除匀速反例，估计取证和进球的收益。"""
from pathlib import Path

import torch

from lesson6 import step
from lesson36 import centers
from lesson36_world import limit
from lesson38_opencl import Planner
from lesson38_plan import propose
from lesson40_plan import information
from lesson40_world import offset
from lesson41_plan import edges
from lesson41_sense import draw

POLICIES = ("上课基线", "连续搜索", "反例探测", "自主停止")
S = 32


class GPU(Planner):
    source = Path(__file__).with_name("lesson42_opencl.cl")
    channels = 3


def narrow(lo, hi, w, time, y, bounce, cross):
    """对同一初始几何，匀速反弹当且仅当 (y-bottom)/t ≤ v ≤ (y-top)/t。"""
    t = time.clamp_min(.0001)
    a = ((y-w[..., 2])/t)[..., None]
    b = ((y-w[..., 1])/t)[..., None]
    # 板长/时间大于每个方向的速度范围宽度，穿过后至多剩一段。
    right = lo.new_tensor([-.0785, .0785]) > (a+b)*.5
    hit = bounce[..., None]
    low = torch.where(hit, torch.maximum(lo, a), torch.where(right, torch.maximum(lo, b), lo))
    high = torch.where(hit, torch.minimum(hi, b), torch.where(right, hi, torch.minimum(hi, a)))
    return torch.where(cross[..., None], low, lo), torch.where(cross[..., None], high, hi)


def bounds(trace, walls):
    """仅用已观察到的过线记录约束每个假想几何的速度。"""
    px, py, vx, vy, _, hit = trace.unbind(-1)
    dt = (walls[..., :1]-px[:, None])/torch.where(vx == 0, 1., vx)[:, None]
    crossed = ((dt > 0) & (dt <= 1) & (vx[:, None] != 0)) | hit[:, None].bool()
    crossed &= hit[:, None].bool() | (((px+vx)[:, None]-walls[..., :1]).abs() > .0005)
    lo = walls.new_tensor([-.095, .062]).expand(*walls.shape[:2], 2)
    hi = walls.new_tensor([-.062, .095]).expand_as(lo)
    for i in crossed.any((0, 1)).nonzero().flatten():
        y = py[:, i, None]+dt[..., i]*vy[:, i, None]
        lo, hi = narrow(lo, hi, walls, i+dt[..., i], y, hit[:, i, None].bool(), crossed[..., i])
    return torch.stack([lo, hi], -1).flatten(-2)


def forecast(p, v, goal, walls, initial, actions, count, start, gpu):
    delay = 4*(torch.arange(actions.size(1))//count)
    if gpu is not None:
        extra = p.new_tensor([start, count]).expand(len(p), 1, 2)
        return gpu(p, v, goal, extra, actions, torch.cat([walls, initial], -1), True)
    # 互动页和 GPU 核使用相同的约束与计分。每段继续观察到末帧。
    p, v = p[:, None, None], v[:, None, None]
    w = walls[:, None]
    lo, hi = initial[:, None, :, ::2], initial[:, None, :, 1::2]
    pattern = torch.zeros(len(p), actions.size(1), walls.size(1), dtype=torch.long)
    distances = []
    for i in range(32):
        v = v+actions[:, :, None]*(delay == i)[None, :, None, None]
        vx = v[..., 0]
        dt = (w[..., 0]-p[..., 0])/torch.where(vx == 0, 1., vx)
        cross = (vx != 0) & (dt > 0) & (dt <= 1)
        t = start+i+dt
        y = p[..., 1]+dt*v[..., 1]
        shift = offset(w, t)
        hit = cross & (y >= w[..., 1]+shift) & (y <= w[..., 2]+shift)
        lo, hi = narrow(lo, hi, w, t, y, hit, cross)
        pattern |= hit.long() << (i//8)
        p = torch.stack([torch.where(hit, 2*w[..., 0]-p[..., 0], p[..., 0]), p[..., 1].expand_as(hit)], -1)
        v = torch.stack([torch.where(hit, -vx, vx), v[..., 1].expand_as(hit)], -1)
        p, v = step(p, v)
        distances.append((p-goal[:, None, None]).square().sum(-1))
    hold = torch.stack(distances, -1).unfold(-1, 3, 1).amax(-1).amin(-1).sqrt()
    return torch.stack([hold, pattern.float(), (lo > hi).all(-1).float()], -1)


def candidates(models, images, target, p, v, walls, start):
    proposals = propose(models, images, target, dict(pos=p, vel=v, walls=walls), centers(target))
    angle = (torch.arange(96)+.5)*(2*torch.pi/96)
    rim = 1.4*torch.stack([angle.cos(), angle.sin()], -1)
    return torch.cat([proposals, rim.expand(len(p), -1, 2), edges(p, v, walls, start)], 1)


def plan(models, images, target, p, v, state, trace, policy, start, reached, gpu):
    prob = state["prob"]
    kinds = torch.arange(5).expand_as(prob)
    pause, _ = draw(state, kinds == 4, S)
    other, _ = draw(state, (kinds == 1) | (kinds == 2), S)
    other[:, S//2:], _ = draw(state, (kinds == 0) | (kinds == 3), S//2)
    other[:, :4] = torch.where(state["exists"][:, None, None], state["example"][:, None], other[:, :4])
    walls = torch.cat([pause, other], 1)
    goal = centers(target)
    initial = bounds(trace, walls)
    side = (torch.arange(2*S) < S).expand(len(p), -1)
    confident = (prob.amax(1) > .93) | (state["located"] & ~state["exists"] & (prob.amax(1) > .65))
    stop = (policy == 3) & (start == 48) & confident

    def rank(actions):
        table = forecast(p, v, goal, walls, initial, actions, actions.size(1)//5, start, gpu)
        distance, pattern, rejects = table.unbind(-1)
        gain = information(pattern, side)
        direction = information(pattern, walls[..., 3] < 0)
        # 除了反驳匀速，还要求停顿预测的结果在其它假设里少见。
        key = pattern.long()
        counts = pattern.new_zeros((*pattern.shape[:2], 16))
        votes = counts.scatter_add(-1, key, torch.ones_like(pattern))
        yes = counts.scatter_add(-1, key, side[:, None].float().expand_as(pattern))
        purity = (yes/votes.clamp_min(1)).gather(-1, key[..., :S])
        power = (rejects[..., :S]*purity).mean(-1)
        losses = (distance > 2.8).float()+.04*distance.clamp_max(20)
        risk = .5*losses.mean(-1)+.5*losses[..., :S].mean(-1)
        value = 1.3*power+.32*gain+.07*direction
        score = torch.where(stop[:, None], -risk, value-.15*risk*(~reached)[:, None])
        return score, gain

    actions = candidates(models, images, target, p, v, walls, start)
    actions = actions.repeat(1, 5, 1)
    # 每个时刻先粗搜再细搜，保留上一轮的原提案。
    delta = torch.quasirandom.SobolEngine(2, scramble=True, seed=421).draw(24)*2-1
    delta *= torch.linspace(.008, .16, len(delta))[:, None]
    delta[0] = 0
    score, gain = rank(actions)
    for count, scale in ((12, 1.), (6, .17)):
        best = score.unflatten(1, (5, -1)).topk(count, dim=2).indices
        keep = actions.unflatten(1, (5, -1)).gather(2, best[..., None].expand(-1, -1, -1, 2))
        actions = limit((keep[:, :, :, None]+delta*scale).reshape(len(p), -1, 2))
        score, gain = rank(actions)
    choice = score.argmax(1)
    idx = torch.arange(len(p)), choice
    act = torch.where((stop & reached)[:, None], 0., actions[idx])
    at = start+4*(choice//(actions.size(1)//5))
    return dict(action=act, at=at, decided=start, gain=gain[idx], stop=stop)
