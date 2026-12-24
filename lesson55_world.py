"""第55课。只用前16帧和假想板审查候选，真实干扰由执行器另行提供。"""
import torch

import lesson52_plan as plan
import lesson54_world as env
from lesson50_world import disturb
from lesson51_world import chunk, observed, unique

TEST = (55101, 55102, 55103)
CHECK = (55201, 55202, 55203)
# 沿用上课的指令编号，7号是随机组专属，不能进入本课的任何决策。
IDS = (0, 1, 2, 3, 4, 5, 6, 8)


def refine(center):
    """第二轮沿最弱方向改变幅度、角度，并尝试限幅和偏转同时发生。"""
    low, angle = center.unbind(-1)
    sign = torch.where(angle < 0, -1., 1.)
    cap = angle == 0
    ratio = torch.stack([(low-.05).clamp_min(.35), (low+.05).clamp_max(.70),
                         torch.where(cap, low, .40), torch.where(cap, low, .65)], -1)
    ratio[..., :2] = torch.where(cap[..., None], ratio[..., :2], 1.)
    turn = torch.stack([torch.where(cap, 0., 20.*sign), torch.where(cap, 0., 45.*sign),
                        torch.where(cap, -30., angle), torch.where(cap, 30., angle)], -1)
    return torch.stack([ratio, turn], -1)


def inspect(fields, trace, pool, gpu):
    pos, vel, goal, state, reached = fields
    n, k = pool.shape[:2]
    boards = plan.hypotheses(state, trace, n, 6)
    prior = torch.stack([(trace[:, -1, :2]-goal).square().sum(-1), (pos-goal).square().sum(-1)], 1)

    def probe(settings):
        ratio, angle = settings.unbind(-1)
        command = pool[:, :, None, :2].expand(-1, -1, ratio.size(2), -1)
        a = disturb(command.reshape(-1, 2), ratio.flatten(), angle.flatten()).view(n, -1, 2)
        waits = pool[:, :, 2].long().repeat_interleave(ratio.size(2), 1)
        table = plan.rollout(pos, vel, goal, boards, a, waits, prior, gpu)
        return plan.terminal(table, state, reached).view(n, k, -1)

    common = pool.new_tensor([[1, 0], [.4, 0], [.65, 0], [1, -32], [1, 32]]).expand(n, k, -1, -1)
    first = probe(common)
    baseline, initial = first[:, :, 0], first[:, :, 1:]
    worst = initial.argmin(2)
    center = common[0, 0, 1:][worst]
    fixed = pool.new_tensor([[.35, 0], [.70, 0], [.525, -39], [.525, 39]]).expand(n, k, -1, -1)
    active = refine(center)
    second = probe(torch.cat([fixed, active], 2))
    results = []
    for trial, score in ((fixed, second[:, :, :4]), (active, second[:, :, 4:])):
        settings = torch.cat([common[:, :, 1:], trial], 2)
        signals = torch.cat([initial, score], 2)
        minimum, idx = signals.min(2)
        fault = settings[torch.arange(n)[:, None], torch.arange(k), idx]
        # 同时看最坏分与跌幅，避免本来就差、几乎跌不动的方案靠低跌幅胜出。
        drop = (baseline-minimum).clamp_min(0)
        safety = .20*minimum-.10*drop
        adjust = safety-safety[:, :1]
        results.append(torch.stack([*fault.unbind(-1), drop, adjust, baseline, minimum,
                                    worst.float(), idx.float()], -1))
    return torch.stack(results, 1)


@torch.no_grad()
def challenge(opened, pool, gpu):
    """同一观察和同一目标只推演一次。对固定与主动审查各用 4+4 个故障。"""
    reps, inv, trace = unique(opened)
    fields = observed(opened)
    assert torch.equal(pool, pool[reps][inv])
    rows = [inspect(chunk(fields, ix), trace[ix], pool[ix], gpu) for ix in reps.split(12)]
    return torch.cat(rows)[inv]


def pressure(seed, pool, gpu):
    op, wall = env.inputs(seed, len(pool) == env.N)
    return challenge(env.lab.opening(op, wall), pool, gpu)
