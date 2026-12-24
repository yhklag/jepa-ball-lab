"""第56课。扩充候选只看第16帧能观察到的内容，裁判另行选择故障。"""
import torch

import lesson54_world as env
from lesson55_world import IDS, chunk, plan

TEST = (56101, 56102, 56103)
CHECK = (56201, 56202, 56203)


def propose(fields, trace, pool, gpu):
    """为扩充组单独搜索。保留0号作差分参考，最终只允许新增一条。"""
    pos, vel, goal, state, reached = fields
    n = len(pos)
    # 一半覆盖全圆，另一半调整原指令和网络提议的方向、大小与时刻。
    a, t = plan.polar(pos, 16, 16)
    u = plan.sample(16, 3, 560)*2-1
    origin = pool[:, torch.arange(16) % pool.size(1)]
    local = plan.limit(origin[..., :2]+.65*u[:, :2])
    delay = (origin[..., 2]+8*u[:, 2]).round().clamp(0, 16)
    moves = torch.cat([a, local], 1)
    times = torch.cat([t, delay], 1)
    candidates = torch.cat([moves, times[..., None]], -1)
    level = moves.new_tensor([1., .4, .525, .65])
    actions = (moves[:, :, None]*level[:, None]).flatten(1, 2)
    waits = times.long().repeat_interleave(len(level), 1)
    values = []
    for ix in torch.arange(n).split(12):
        p, v, g, z, hit = chunk(fields, ix)
        prior = torch.stack([(trace[ix, -1, :2]-g).square().sum(-1), (p-g).square().sum(-1)], 1)
        boards = plan.hypotheses(z, trace[ix], len(ix), 8)
        table = plan.rollout(p, v, g, boards, actions[ix], waits[ix], prior, gpu)
        values.append(plan.terminal(table, z, hit))
    score = torch.cat(values).view(n, -1, 4)
    caps = score[..., 1:]
    quality = .2*score[..., 0]+.55*caps.mean(-1)+.25*caps.amin(-1)
    duplicate = (candidates[:, :, None]-pool[:, None]).abs().amax(-1).lt(1e-5).any(2)
    j = quality.masked_fill(duplicate, -torch.inf).argmax(1)
    return torch.stack([pool[:, 0], candidates[torch.arange(n), j]], 1)


def extra(team, controllers, op, wall, gpu):
    d = env.prev.forecasts(team, controllers, op, wall, gpu, expand=propose)
    return {k: d[k][:, 1:] for k in ("x", "pool")}


def combine(original, more):
    return {k: torch.cat([original[k][:, IDS], more[k]], 1) for k in ("x", "pool")}


def matched(opened, pool, test, gpu):
    """把初选最弱的同一力度和偏角施给所有候选，观察、假想板和末推规则保持一致。"""
    from lesson50_world import disturb
    from lesson51_world import observed, unique

    reps, inv, trace = unique(opened)
    fields = observed(opened)
    assert torch.equal(pool, pool[reps][inv])
    torch.testing.assert_close(test, test[reps][inv])
    k = pool.size(1)
    result = []
    for ix in reps.split(12):
        pos, vel, goal, state, hit = chunk(fields, ix)
        prior = torch.stack([(trace[ix, -1, :2]-goal).square().sum(-1), (pos-goal).square().sum(-1)], 1)
        boards = plan.hypotheses(state, trace[ix], len(ix), 6)
        ratio, angle = test[ix].repeat_interleave(k, 0).unbind(1)
        a = disturb(pool[ix, :, :2].reshape(-1, 2), ratio, angle).view(len(ix), k, 2)
        table = plan.rollout(pos, vel, goal, boards, a, pool[ix, :, 2].long(), prior, gpu)
        result.append(plan.terminal(table, state, hit))
    return torch.cat(result)[inv]
