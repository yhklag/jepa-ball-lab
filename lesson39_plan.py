"""第三十九课。区分能带来信息的行动和能让下一次选择变好的行动。"""
from pathlib import Path

import torch

from lesson36 import centers
from lesson36_world import INTERVAL, limit
from lesson38_opencl import Planner
from lesson38_plan import loss, mirrors, propose, risk
from lesson39_world import move

POLICIES = ("只信竖板", "直接规划", "奖励分歧", "任务价值", "按预算决策")
TURNS = 5


class GPU(Planner):
    source = Path(__file__).with_name("lesson39_opencl.cl")
    channels = 8  # 当前损失、是否反弹、五个瞄准方向和一次滑行


def scores(p, v, goal, actions, walls, start, gpu):
    """所有组共享 92 个候选。先推演一段，余下还有时间时再试六种后续方式。"""
    future = start+INTERVAL < TURNS*INTERVAL
    aims = mirrors(goal)
    if gpu is not None:
        stamp = p.new_full((len(p), 1, 2), start)
        return gpu(p, v, goal, torch.cat([aims, stamp], 1), actions, walls, future)
    route, speed, event = move(p[:, None, None], v[:, None, None]+actions[:, :, None], walls[:, None], start)
    parts = [loss(route, goal), event.float()]
    if future:
        end = route[..., -1, :]
        for aim in [*aims.unbind(1), None]:
            vel = speed if aim is None else speed+limit((aim[:, None, None]-end)/15-speed)
            later, _, _ = move(end, vel, walls[:, None], start+INTERVAL)
            parts.append(loss(torch.cat([route[..., -2:, :], later], -2), goal))
    return torch.stack(parts, -1)


def information(cost, event):
    """cost 的末两维是结构假设和后续方式。只允许按可辨认的反弹/未反弹结果分支。"""
    p = event.mean(-1)
    entropy = -(p*p.clamp_min(1e-7).log2()+(1-p)*(1-p).clamp_min(1e-7).log2())
    first = cost.mean(-2).amin(-1)
    yes = (cost*event[..., None]).mean(-2).amin(-1)
    no = (cost*(1-event[..., None])).mean(-2).amin(-1)
    return entropy, (first-yes-no).clamp_min(0)


def select(table, actions, left, slots, policy):
    """按代价最小选动作。最后一次出手后不能利用信息，再有分歧也不给探索奖励。"""
    paid = actions.norm(dim=-1) > 1e-6
    available = left[:, None]-paid.long()
    now, event = table[..., 0], table[..., 1]
    price = .12*(1-left.float()/slots).clamp_min(0) if policy in (0, 4) else torch.zeros_like(left).float()
    cost = risk(now)
    gain = value = torch.zeros_like(cost)
    if slots > 1:
        # 最后一个后续选项始终允许滑行。当前若已进圈，预测无需再花推力。
        charge = torch.tensor([1., 1., 1., 1., 1., 0.])
        trials = torch.minimum(now[..., None], table[..., 2:]+.025+price[:, None, None, None]*charge)
        trials[..., :-1].masked_fill_((available < 1)[..., None, None], 5.)
        cost = risk(trials.transpose(-1, -2)).amin(-1)
        gain, value = information(trials, event)
        value = torch.where(available > 0, value, 0.)
    direct = (cost+paid*price[:, None]).masked_fill(available < 0, torch.inf)
    if policy == 2:
        bonus = .08*gain*(available > 0)
    elif policy == 1:
        bonus = torch.zeros_like(cost)
    else:
        bonus = .9*value
    normal = direct.argmin(1)
    chosen = (direct-bonus).argmin(1)
    idx = torch.arange(len(left)), chosen
    return dict(action=actions[idx], entropy=gain[idx], value=value[idx], probe=chosen != normal,
                price=price, index=chosen)


def decide(models, images, target, pos, velocity, belief, left, turn, policy, gpu):
    goal = centers(target)
    walls = belief["walls"]
    state = dict(pos=pos, vel=velocity, walls=walls[:, :, 0])
    actions = propose(models, images, target, state, goal)
    start = turn*INTERVAL
    table = scores(pos, velocity, goal, actions, walls, start, gpu)
    result = select(table, actions, left, TURNS-turn, policy)
    return result
