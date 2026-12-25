"""第75课。同一开场分别执行两种首推。实际的另一条轨迹只用作训练或判卷。"""
import json

import torch

import lesson74_eval as prev
import lesson74_world as world
from experiment import RUNS
from lesson54_world import N, inputs, lab, disturbance


def candidates(op):
    pos, vel, target = world.first.opening(op)[2:5]
    return propose(pos, vel, target)


def propose(pos, vel, target):
    action, probe = world.design(pos, vel, target)
    obs = torch.cat([pos/32, vel/2, world.first.centers(target)/32,
                     action.flatten(1)/1.4, probe.flatten(1), probe[:, 1]-probe[:, 0]], 1)
    return action, probe, obs


def evidence(scene, twin):
    real, other = world.observe(scene), world.observe(twin)
    split = (real["horizontal"]-other["horizontal"]).abs().amax(1) > .001
    return torch.stack([real["location"].bool(), split], 1)


def history(lesson):
    data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
    return data["seeds"], data["stats"][4]["audit"]


@torch.no_grad()
def paired(s, i, audit, team, controllers, gpu):
    r = slice(i*N, (i+1)*N)
    op, wall = inputs(s, True)
    action, _, obs = candidates(op)
    scenes = [world.opening(op, wall, a) for a in action.unbind(1)]
    pools = [torch.tensor(audit["pool"][r]), world.generate(team, controllers, scenes[1], gpu)]
    x = torch.stack([world.factors(z, p, gpu) for z, p in zip(scenes, pools)], 1)
    visible = torch.stack([evidence(z, world.opening(op, lab.uniform(wall), a))
                           for z, a in zip(scenes, action.unbind(1))], 1)
    normal, cap = torch.tensor(audit["four_strict"][r])[:, :2].unbind(1)
    old = torch.stack([cap, normal, cap & normal & torch.tensor(audit["proof"][r])], 2)
    test = torch.tensor(audit["test"][r])
    ratios = [disturbance(N, s, mode)[1:] for mode in (1, 0)]+[test.unbind(1)]
    outcomes = [prev.execute(team, controllers, op, wall, torch.full((N,), 4), action[:, 1],
                             pools[1], ratio, angle, gpu)["strict"] for ratio, angle in ratios]
    new = torch.stack([outcomes[0], outcomes[1], outcomes[0] & outcomes[1] & outcomes[2]], 2)
    return dict(obs=obs, x=x, evidence=visible, y=torch.stack([old, new], 1).float())
