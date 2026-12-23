"""第三十八课的规划器。只接收从画面得到的状态、几何假设和网络提案。"""
import torch

from lesson5_world import ACTIONS, TARGET_RADIUS
from lesson36 import centers, decide
from lesson36_world import HOLD, INTERVAL, limit
from lesson38_world import move
from physics import RADIUS, SIZE


def mirrors(goal):
    x, y = goal.unbind(-1)
    return torch.stack([goal, torch.stack([x, 2*RADIUS-y], -1),
                        torch.stack([x, 2*(SIZE-RADIUS)-y], -1),
                        torch.stack([2*RADIUS-x, y], -1),
                        torch.stack([2*(SIZE-RADIUS)-x, y], -1)], -2)


def propose(models, images, target, state, goal):
    """各新组候选相同，含网络、原格点、直达和借外墙反弹的提案。"""
    actor = decide(models[0], models[2], images, target)
    p, v = state["pos"], state["vel"]
    # 用镜面目标求到达速度，裁剪到允许的冲量。另采样贴近上、下边界的绕行点。
    bank = mirrors(goal)
    x = state["walls"][:, :, 0].mean(1, keepdim=True)
    x = x + (goal[:, :1]-x).sign()*p.new_tensor([.8, 4.])
    reflect = torch.where(p[:, :1] < SIZE/2, 2*RADIUS-x, 2*(SIZE-RADIUS)-x)
    x = torch.cat([x, reflect], 1)
    y = p.new_tensor([2.5, 5., 27., 29.])
    waypoints = torch.stack(torch.broadcast_tensors(x[:, :, None], y), -1).flatten(1, 2)
    wishes = torch.cat([(bank-p[:, None])/15, (bank-p[:, None])/10,
                        (waypoints-p[:, None])/INTERVAL], 1)
    return torch.cat([actor[:, None], p.new_tensor(ACTIONS).expand(len(p), -1, 2),
                      limit(wishes-v[:, None])], 1)


def loss(track, goal):
    distance = (track-goal[:, None, None, None]).square().sum(-1)
    worst = distance.unfold(-1, HOLD, 1).amax(-1).amin(-1).sqrt()
    # 先争取连续三帧进圈，再给边界留些余量。
    return (worst > TARGET_RADIUS-.2).float()+.04*worst.clamp_max(20)


def risk(cost):
    return .9*cost.mean(-1)+.1*cost.amax(-1)


def continuations(routes, end_v, walls, goal):
    """各假设共享后续瞄准方式。允许读取届时从画面能估计的球速和位置。"""
    end = routes[..., -1, :]
    for aim in mirrors(goal).unbind(1):
        impulse = limit((aim[:, None, None]-end)/15-end_v)
        future, _, _ = move(end, end_v+impulse, walls[:, None])
        yield loss(torch.cat([routes[..., 1-HOLD:, :], future], -2), goal)


def plan(models, images, target, state, policy, turn, backend=None):
    goal = centers(target)
    actions = propose(models, images, target, state, goal)
    walls = state["walls"]
    if policy in (1, 6):
        walls = walls.mean(1, keepdim=True)
    p, v = state["pos"][:, None, None], state["vel"][:, None, None]
    lookahead = turn == 1 and policy in (4, 5, 6)
    if backend is not None:
        scores = backend(state["pos"], state["vel"], goal, mirrors(goal), actions, walls, lookahead)
        now, bounced = scores[..., 0], scores[..., 1]
        trials = scores[..., 2:].unbind(-1)
    else:
        routes, end_v, bounced = move(p, v+actions[:, :, None], walls[:, None])
        now = loss(routes, goal)
        trials = continuations(routes, end_v, walls, goal) if lookahead else ()
    cost = risk(now)
    # 先跨挡板汇总风险，再比较瞄准方式，不能逐个假设取最优答案。
    for later in trials:
        cost = torch.minimum(cost, risk(torch.minimum(now, later+.025)))
    # 观测为是否反弹，确定性假设下这一位的熵等于它提供的预期信息量。
    prob = bounced.float().mean(-1)
    def entropy(q):
        return -q*q.clamp_min(1e-7).log2()
    gain = entropy(prob)+entropy(1-prob)
    ordinary = cost.argmin(1)
    probe = turn == 1 and policy in (3, 5)
    selected = (cost-.08*gain).argmin(1) if probe else ordinary
    idx = torch.arange(len(p), device=p.device), selected
    chosen = None if backend is not None else routes[idx]
    return dict(action=actions[idx], walls=walls, routes=chosen, gain=gain[idx],
                probe=selected != ordinary, count=actions.size(1))
