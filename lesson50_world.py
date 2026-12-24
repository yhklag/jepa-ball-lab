"""第50课。在第16帧封存相同候选，然后按同一故障重放第二推。"""
import torch

import lesson44 as lab
from lesson44_eval import N, bundle
from lesson46 import features, finish, frozen, opening, pick, plan_stage, proposals, second, stack
from lesson47_value import load as auditor
from lesson49_value import load, predict, scores, select

FAULTS = ("正常", "限幅", "失效", "偏转")
TRAIN = tuple(range(50031, 50037))
CAL = (50011, 50012, 50013)
TEST = (50101, 50102, 50103)
CHECK = (50201, 50202, 50203)


def disturbance(n, seed, force=None):
    """三个连续种子各类故障共 n 次。同一开场六种环境共享相同扰动。"""
    gen = torch.Generator().manual_seed(5000000+seed)
    fault = 1+(torch.randperm(n, generator=gen)+seed) % 3
    if force is not None:
        fault.fill_(force)
    r, sign = torch.rand(2, n, generator=gen)
    ratio = torch.where(fault == 1, .35+.35*r, (fault != 2).float())
    angle = (fault == 3)*(20+25*r)*torch.where(sign < .5, -1., 1.)
    return fault, ratio, angle


def disturb(action, ratio, degrees):
    a = torch.deg2rad(degrees)
    x, y = action.unbind(-1)
    return torch.stack([x*a.cos()-y*a.sin(), x*a.sin()+y*a.cos()], -1)*ratio[:, None]


def resources():
    return frozen(), auditor(), load()


def command(routes, index, frame):
    rows = torch.arange(len(index))
    return dict(action=routes["action"][rows, index], at=routes["at"][rows, index],
                gain=routes["gain"][rows, index], decided=frame,
                stop=torch.zeros_like(index, dtype=torch.bool))


def prefix(scene, tails):
    p, v, pos, vel, _, steps, reads, paths, traces = scene[:9]
    return p, v, pos, vel, torch.cat(traces, 1), tails, steps, reads, torch.cat(paths, 1)


def legacy(models, controllers, op, wall, gpu):
    # 只需第45课在停顿题上的正常严格成绩，其余环境严格标记恒为假。
    root = opening(op)
    _, starts = proposals(*root[2:5])
    scene = lab.advance(root, wall, starts[0], 16)
    x, routes = plan_stage(models, scene, gpu, 1)
    b = second(controllers[0], x)[3]["choice"]
    scene = lab.advance(scene, wall, command(routes, b, 16), 32)
    z, tails = plan_stage(models, scene, gpu, 2)
    c = finish(controllers[1], z)[3]["choice"]
    log = lab.replay(op, wall, prefix(scene, tails), c)
    return lab.evaluate_route(op, wall, log, torch.full_like(c, 4))["strict"]


@torch.no_grad()
def tree(models, tools, op, wall, truth, fault, ratio, angle, gpu=None, detail=False, paired=True):
    controllers, review, (nets, settings) = tools
    root = opening(op)
    x0, starts = proposals(*root[2:5])
    first = select(scores(predict(nets, x0), settings))[:, -1]
    start = command({k: torch.stack([s[k] for s in starts], 1) for k in ("action", "at", "gain")}, first, 0)
    opened = lab.advance(root, wall, start, 16)
    x, routes = plan_stage(models, opened, gpu, 1)
    b = second(controllers[0], x)[3]["choice"]
    x1 = features(x)
    c1, _ = review(1, x1, b)
    rows = torch.arange(len(first))
    out = dict(first=first, truth=truth, fault=fault, ratio=ratio, angle=angle,
               x0=x0[rows, first], x1=x1, c1=c1, planned=routes["action"], at=routes["at"])
    modes, logs = [], []
    for broken in ((False, True) if paired else (True,)):
        children, branches = [], []
        for j in range(3):
            action = pick(routes, j)
            if broken:
                action["action"] = disturb(action["action"], ratio, angle)
            # 执行器回执只在出手后给出实际向量，用于相机解算及第48帧纠偏。
            scene = lab.advance(opened, wall, action, 32)
            z, tails = plan_stage(models, scene, gpu, 2)
            c = finish(controllers[1], z)[3]["choice"]
            x2 = features(z)
            c2, _ = review(2, x2, c)
            pre = prefix(scene, tails)
            ends = [lab.replay(op, wall, pre, k) for k in range(3)]
            y = lab.referee(op, wall, truth, ends)
            children.append(dict(x2=x2, c2=c2, executed=action["action"],
                                 strict=y["strict"], hit=y["hit"], kind=y["kind"]))
            if detail:
                branches.append(ends)
        modes.append(stack(children))
        if detail:
            logs.append(branches)
    out.update(stack(modes if paired else modes*2))
    return (out, logs[-1]) if detail else out


@torch.no_grad()
def collect(models, tools, seed, gpu, history=False, measure_old=False):
    op, walls, order = bundle(N, seed)
    if history:
        order = order[(order >= 4*N) & (order < 5*N)]
    start = tuple(v[order % N] for v in op)
    wall = walls[order]
    truth = torch.where(order//N == 5, torch.where(wall[:, 3] > 0, 2, 1), order//N)
    event = [v[order % N] for v in disturbance(N, seed, 0 if history else None)]
    d = tree(models, tools, start, wall, truth, *event, gpu, paired=not history)
    d["old"] = torch.zeros_like(truth, dtype=torch.bool)
    if measure_old:
        d["old"][truth == 4] = legacy(models, tools[0], op, walls[4*N:5*N], gpu)[order[truth == 4] % N]
    return {k: v[order.argsort()] for k, v in d.items()}
