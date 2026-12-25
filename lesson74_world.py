"""第74课。先从图像设计首推，完整保留各自的观察，再提出第二推。"""
import torch

import lesson44 as lab
import lesson46_first as first
import lesson52_plan as plan
import lesson54_world as env
from lesson46 import plan_stage, second
from lesson51_world import chunk, observed, push, unique
from lesson55_world import IDS
from lesson56_world import propose


def design(pos, vel, target):
    # 第46课的几何实验。仅用观察到的初态，同时评估同一推力在成对快慢板上的碰撞差。
    features, steps = first.proposals(pos, vel, target)
    candidates = torch.stack([s["action"] for s in steps], 1)
    x = features[:, :, :5]
    # 已有探测能同样好地区分假设时，避免为换首推而换。
    utility = x @ x.new_tensor([1., .13, .15, .06, 0.])
    use = (x[:, 1, 0] > x[:, 0, 0]) & (utility[:, 1] > utility[:, 0])
    candidates[~use, 1] = candidates[~use, 0]
    x[~use, 1] = x[~use, 0]
    return candidates, x


def opening(op, wall, action):
    return lab.advance(first.opening(op), wall, push(action, torch.zeros(len(wall), dtype=torch.long), 0), 16)


def observe(scene):
    _, _, trace = unique(scene)
    hit = trace[:, :, 5] > 0
    t = torch.where(hit.any(1), hit.int().argmax(1)+1, 0)
    return dict(contact=t, horizontal=trace[:, :, 4], location=scene[6][0]["located"])


def generate(models, controllers, scene, gpu):
    # 控制器、提议器与固定首推相同。所有输入均来自这一次真实的16帧观察。
    features, routes = plan_stage(models, scene, gpu, 1)
    chosen = second(controllers[0], features)[3]["choice"]
    row = torch.arange(len(chosen)), chosen
    pos, vel, goal, state, reached = fields = observed(scene)
    x = torch.cat([routes["action"][row], (routes["at"][row]-16)[:, None]/16,
                   pos/32, vel/2, goal/32, state["prob"], state["located"][:, None],
                   reached[:, None], features["routes"][row]], 1)
    reps, inv, trace = unique(scene)
    original = env.prev.proposals(x[reps])
    parts = chunk(fields, reps), trace[reps], original, gpu
    pool = torch.cat([env.expand(*parts)[:, IDS], propose(*parts)[:, 1:]], 1)
    return pool[inv]


def factors(scene, pool, gpu):
    """所有动作通过同一物理检验。不提供编号、来源、上轮名次、真实板位与真实故障。"""
    fields = observed(scene)
    reps, inv, trace = unique(scene)
    assert torch.equal(pool[reps[inv]], pool)
    out = []
    for ix in reps.split(16):
        p, v, g, z, hit = chunk(fields, ix)
        history = trace[ix]
        boards = plan.hypotheses(z, history, len(ix), 12)
        prior = torch.stack([(history[:, -1, :2]-g).square().sum(1), (p-g).square().sum(1)], 1)
        actions = pool[ix]
        a, t = plan.stress(actions)
        table = plan.rollout(p, v, g, boards, a, t, prior, gpu)
        dist, pattern, reject, _, _ = table.unbind(-1)
        score = plan.terminal(table, z, hit)
        # 同一反馈下选同一条末推。独立估计排除匀速的可能性、进球机会和第二段遇板情况。
        bits = pattern[..., :12]
        seen = (bits > 0) | z["located"][:, None, None, None]
        proof = plan.feedback(seen*reject[..., :12], bits)/12
        reach = plan.feedback((dist[..., 12:] <= 3.).float(), pattern[..., 12:])/12
        event = bits[:, :, 0].long()
        contact = (event > 0).float().mean(-1)
        repeated = ((event & (event-1)) > 0).float().mean(-1)
        preview = torch.stack([score, proof, reach, contact, repeated], -1).reshape(len(ix), 9, -1)
        base = torch.cat([p/32, v/2, g/32, z["prob"], z["located"][:, None],
                          hit[:, None], (history[:, :, 5].sum(1)/3)[:, None]], 1)
        commands = actions/actions.new_tensor([1.4, 1.4, 16])
        velocity = (v[:, None]+actions[..., :2])/3
        out.append(torch.cat([base[:, None].expand(-1, 9, -1), commands, velocity, preview], 2))
    return torch.cat(out)[inv]
