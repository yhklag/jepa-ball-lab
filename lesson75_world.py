"""第75课。独立开场的候选与执行。两臂的执行回执只交给裁判。"""
import torch

import lesson74_eval as prev
import lesson74_world as world
import lesson75_data as data
from lesson54_world import N, OLD, inputs, lab, disturbance

TEST = (75101, 75102, 75103)
CHECK = (75201, 75202, 75203)


@torch.no_grad()
def prepare(team, controllers, gpu, refs, s):
    op, wall = inputs(s, s in OLD)
    # 两个简单对照及第55课检验条件自第58课起被冻结，省去其后各课的其他策略。
    return observe(op, wall, reference(team, controllers, op, wall, gpu, refs), team, controllers, gpu)


def reference(team, controllers, op, wall, gpu, refs):
    _, base58, earlier, models = refs[:4]
    original = world.env.prev.forecasts(team, controllers, op, wall, gpu, expand=world.env.expand)
    visible = prev.prior.combine(original, prev.prior.extra(team, controllers, op, wall, gpu))
    evidence = prev.prior.prepare(models, op, wall, visible, gpu)
    return prev.prior.last.v58.decide(base58, earlier, visible, evidence)


def observe(op, wall, base, team, controllers, gpu):
    action, probe, obs = data.candidates(op)
    scenes = [world.opening(op, wall, a) for a in action.unbind(1)]
    pool = torch.stack([base["pool"], world.generate(team, controllers, scenes[1], gpu)], 1)
    x = torch.stack([world.factors(z, pool[:, j], gpu) for j, z in enumerate(scenes)], 1)
    visible = [world.observe(z) for z in scenes]
    return dict(action=action, probe=probe, obs=obs, pool=pool, x=x,
                simple=base["order"][:, :2], simpleScores=base["scores"][:, :2],
                anchor=base["anchor"], test=base["test"],
                **{k: torch.stack([v[k] for v in visible], 1) for k in visible[0]})


@torch.no_grad()
def trials(team, controllers, gpu, s, d):
    op, wall = inputs(s, True)
    ix = slice(None) if s in OLD else slice(4*N, 5*N)
    actions, pools = d["action"][ix], d["pool"][ix]
    results = {}
    for arm in range(2):
        conditions = [disturbance(N, s, 0)[1:]]
        if s not in OLD:
            conditions += [disturbance(N, s, 1)[1:], d["test"][ix].unbind(1)]
        for mode, (r, a) in enumerate(conditions):
            results[arm, mode] = prev.execute(team, controllers, op, wall, torch.full((N,), 4),
                                             actions[:, arm], pools[:, arm], r, a, gpu)
    return results
