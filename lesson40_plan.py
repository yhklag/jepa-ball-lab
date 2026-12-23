"""第 40 课。挑选推力和施力时刻，预估它们能提供多少运动证据。"""
from pathlib import Path

import torch

from lesson36 import centers
from lesson38_opencl import Planner
from lesson38_plan import propose
from lesson40_filter import sample
from lesson40_world import move

POLICIES = ("只看目标", "定时探测", "择时探测", "扩展规律", "证据不足暂缓")


class GPU(Planner):
    source = Path(__file__).with_name("lesson40_opencl.cl")


def information(pattern, dynamic):
    """I(动静类别, 四个八帧窗的碰撞模式)。不同静板间的分歧不算动静信息。"""
    bins = dynamic.size(1)
    event = pattern.long()
    counts = pattern.new_zeros((*pattern.shape[:-1], 16))
    total = counts.scatter_add(-1, event, torch.ones_like(pattern))
    yes = counts.scatter_add(-1, event, dynamic[:, None].float().expand_as(pattern))

    def uncertainty(a, b):
        # 条件熵乘以各分支出现的概率，约定 0 log 0 = 0。
        def f(x):
            return x*x.clamp_min(1.).log2()
        return (f(b)-f(a)-f(b-a)).sum(-1)/bins

    return (uncertainty(yes.sum(-1, keepdim=True), total.sum(-1, keepdim=True))
            -uncertainty(yes, total)).clamp(0, 1)


def forecast(p, v, goal, walls, actions, count, start, gpu):
    delay = 4*(torch.arange(actions.size(1))//count)
    if gpu is not None:
        extra = p.new_tensor([start, count]).expand(len(p), 1, 2)
        table = gpu(p, v, goal, extra, actions, walls, False)
        return table[..., 0], table[..., 1], delay
    path, _, hit = move(p[:, None, None], v[:, None, None], walls[:, None], start, 32,
                        actions[:, :, None], delay[None, :, None])
    dist = (path-goal[:, None, None, None]).norm(dim=-1)
    hold = dist.unfold(-1, 3, 1).amax(-1)
    done = (hold <= 3).int().cummax(-1).values
    hit[..., 3:] &= ~done[..., :-1].bool()
    pattern = (hit.unflatten(-1, (4, 8)).any(-1)*torch.tensor([1., 2., 4., 8.])).sum(-1)
    return hold.amin(-1), pattern, delay


def plan(models, images, target, p, v, prior, logw, policy, start, gpu):
    walls, dynamic = sample(*prior[:2], logw)
    state = dict(pos=p, vel=v, walls=walls)
    goal = centers(target)
    actions = propose(models, images, target, state, goal)
    # 所有组共享一圈额外方向，方便大角度转向、重复穿过端点附近。
    angle = (torch.arange(48)+.5)*(2*torch.pi/48)
    rim = 1.4*torch.stack([angle.cos(), angle.sin()], -1)
    actions = torch.cat([actions, rim.expand(len(p), -1, 2)], 1)
    count = actions.size(1)
    if policy >= 2:
        actions = actions.repeat(1, 5, 1)
    distance, pattern, delays = forecast(p, v, goal, walls, actions, count, start, gpu)
    gain = information(pattern, dynamic)
    loss = (distance > 2.8).float()+.04*distance.clamp_max(20)
    cost = .9*loss.mean(-1)+.1*loss.amax(-1)
    bonus = (4. if start == 16 else 3.) if policy else 0.
    choice = (cost-bonus*gain).argmin(1)
    idx = torch.arange(len(p)), choice
    return actions[idx], delays[choice], gain[idx]
