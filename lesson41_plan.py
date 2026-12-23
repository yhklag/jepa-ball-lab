"""第 41 课。比较两个假设族在同一次推力下的预测分歧。"""
from pathlib import Path

import torch

from lesson36 import centers
from lesson36_world import limit
from lesson38_opencl import Planner
from lesson38_plan import propose
from lesson40_plan import information
from lesson40_world import move
from lesson41_sense import draw

POLICIES = ("动静探测", "针对性探测", "跨时联合", "主动证伪")
PER_SIDE = 40


class GPU(Planner):
    source = Path(__file__).with_name("lesson41_opencl.cl")


def forecast(p, v, goal, walls, actions, count, start, gpu):
    delay = 4*(torch.arange(actions.size(1))//count)
    if gpu is not None:
        extra = p.new_tensor([start, count]).expand(len(p), 1, 2)
        table = gpu(p, v, goal, extra, actions, walls, False)
        return table[..., 0], table[..., 1], delay
    path, _, hit = move(p[:, None, None], v[:, None, None], walls[:, None], start, 32,
                        actions[:, :, None], delay[None, :, None])
    distance = (path-goal[:, None, None, None]).norm(dim=-1)
    hold = distance.unfold(-1, 3, 1).amax(-1)
    pattern = (hit.unflatten(-1, (4, 8)).any(-1)*torch.tensor([1., 2., 4., 8.])).sum(-1)
    return hold.amin(-1), pattern, delay


def edges(p, v, walls, start):
    """也尝试在两种规律预计相差较大的时段，沿直线或借外墙靠近端点。"""
    x = walls[..., 0].mean(1, keepdim=True)
    opposite = torch.where(p[:, :1] < x, 3.2, 60.8)
    xs = torch.cat([x, opposite-x, 60.8-opposite+3.2-x, 2*x-(opposite-x)], 1)
    heights = p.new_tensor([6.8, 7.4, 12.6, 13.2, 18.8, 19.4, 24.6, 25.2])
    xs, ys = torch.broadcast_tensors(xs[:, :, None], heights)
    aim = torch.stack([xs, ys], -1).flatten(1, 2)
    times = p.new_tensor([19, 24, 28, 31] if start == 16 else [4, 8, 13, 19])
    speeds = (aim[:, None]-p[:, None, None])/times[:, None, None]
    return limit(speeds.flatten(1, 2)-v[:, None])


def plan(models, images, target, p, v, state, policy, start, gpu):
    prob = state["prob"]
    kinds = torch.arange(5).expand_as(prob)
    top = prob.argmax(1)
    rival = prob.scatter(1, top[:, None], -1.).argmax(1)
    challenge = (policy == 3) & (start == 48) & (prob.amax(1) >= .35)
    a = kinds == 0 if policy == 0 else kinds == 4
    b = kinds > 0 if policy == 0 else (kinds == 1) | (kinds == 2)
    left, _ = draw(state, a, PER_SIDE)
    right, _ = draw(state, b, PER_SIDE)
    walls = torch.cat([left, right], 1)
    if policy == 3 and start == 48:
        leading, _ = draw(state, kinds == top[:, None], PER_SIDE)
        alternative, _ = draw(state, kinds == rival[:, None], PER_SIDE)
        walls = torch.cat([walls, leading, alternative], 1)
    goal = centers(target)
    proposals = propose(models, images, target, dict(pos=p, vel=v, walls=walls[:, :2*PER_SIDE]), goal)
    angle = (torch.arange(48)+.5)*(2*torch.pi/48)
    rim = 1.4*torch.stack([angle.cos(), angle.sin()], -1)
    aims = edges(p, v, walls[:, :2*PER_SIDE], start)
    actions = torch.cat([proposals, rim.expand(len(p), -1, 2), aims], 1)
    count = actions.size(1)
    actions = actions.repeat(1, 5, 1)
    distance, pattern, delays = forecast(p, v, goal, walls, actions, count, start, gpu)
    side = (torch.arange(2*PER_SIDE) < PER_SIDE).expand(len(p), -1)
    pair = pattern[..., :2*PER_SIDE]
    gain = information(pair, side)
    score = gain
    if start == 16 and policy > 0:
        score = gain+.25*information(pair, walls[..., 3] < 0)
    if policy == 3 and start == 48:
        test = information(pattern[..., 2*PER_SIDE:], side)
        score = gain+.45*test*challenge[:, None]
    distance = distance[..., :2*PER_SIDE]
    loss = (distance > 2.8).float()+.04*distance.clamp_max(20)
    cost = .9*loss.mean(-1)+.1*loss.amax(-1)
    choice = (score-.09*cost).argmax(1)
    idx = torch.arange(len(p)), choice
    if policy == 3 and start == 48:
        challenge &= test[idx] > .001
    return dict(action=actions[idx], at=start+delays[choice], gain=gain[idx], decided=start,
                challenge=challenge, target=top, rival=rival)
