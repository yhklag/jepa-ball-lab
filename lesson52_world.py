"""第52课。保持第45课的首推和末推控制器，隔离改变第二推的贡献。"""
import torch

import lesson44 as lab
import lesson52_net as net
import lesson52_plan as plan
from lesson46 import finish, plan_stage, second
from lesson50_world import disturb, prefix
from lesson51_world import chunk, join, observed, push, unique


def prepare(models, controllers, op, wall, gpu):
    opened = lab.opening(op, wall)
    features, routes = plan_stage(models, opened, gpu, 1)
    old = second(controllers[0], features)[3]["choice"]
    row = torch.arange(len(old)), old
    action = routes["action"][row]
    wait = routes["at"][row]-16
    pos, vel, goal, state, reached = observed(opened)
    x = torch.cat([action, wait[:, None]/16, pos/32, vel/2, goal/32, state["prob"],
                   state["located"][:, None], reached[:, None], features["routes"][row]], 1)
    reps, inverse, trace = unique(opened)
    assert torch.equal(x[reps[inverse]], x)
    return opened, x[reps], reps, inverse, trace


@torch.no_grad()
def teach(models, controllers, op, wall, gpu):
    opened, x, reps, _, trace = prepare(models, controllers, op, wall, gpu)
    fields = observed(opened)
    pool = plan.search(x, 48)
    labels = [plan.predict(chunk(fields, reps[ix]), trace[reps[ix]], pool[ix], gpu, teaching=True)
              for ix in torch.arange(len(x)).split(12)]
    return dict(x=x, y=pool, weights=torch.cat(labels))


def choose(pool, v, margin):
    # 0 号动作永远是完整旧计划的原始指令。优先保留同分的原计划。
    n = len(pool)
    rows = torch.arange(n)
    baseline = torch.zeros(n, dtype=torch.long)
    subsets = [torch.tensor([0, *range(i, i+6)]) for i in (1, 7, 13)]
    inputs = [subsets[i] for i in (0, 0, 0, 1, 2, 1)]
    keys = [v["short"], v["short"]]+[v["total"]]*4
    proposals = [baseline]+[key[:, ix].argmax(1) for key, ix in zip(keys[1:], inputs[1:], strict=True)]
    proposal = torch.stack(proposals, 1)
    idx = torch.stack(inputs)
    picked = idx[torch.arange(len(idx)), proposal]
    scores = v["scores"]
    challenger = picked[:, -1]
    advantage = v["total"][rows, challenger]-v["total"][:, 0]
    gap = scores[rows, challenger]-scores[:, 0]
    allow = (advantage >= margin) & (gap[:, 0] >= 0.) & (gap[:, 1] >= 0.) & (gap[:, 3] >= -.03)
    veto = (challenger != 0) & ~allow
    choice = proposal.clone()
    choice[veto, -1] = 0
    picked[veto, -1] = 0
    return dict(actions=pool[rows[:, None], picked], choice=choice, proposed=proposal,
                veto=veto, advantage=advantage, gap=gap, pools=pool[:, idx], **{k: a[:, idx] for k, a in v.items()})


@torch.no_grad()
def decide(model, prep, gpu, margin):
    opened, x, reps, inverse, trace = prep
    fields = observed(opened)
    old = torch.cat([x[:, :2], (16*x[:, 2:3]).round()], 1)
    broken = dict(model, readout=[head[:1]+head[:0:-1] for head in model["readout"]])
    pool = torch.cat([old[:, None], plan.search(x, 6), net.generate(model, x),
                      net.generate(broken, x)], 1)
    values = [plan.predict(chunk(fields, reps[ix]), trace[reps[ix]], pool[ix], gpu)
              for ix in torch.arange(len(x)).split(12)]
    decisions = choose(pool, join(values), margin)
    return {k: a[inverse] for k, a in decisions.items()}


def play(models, controllers, op, wall, opened, act, ratio, angle, gpu):
    # 到此才把未告知的故障施加在已锁定的指令上。第48帧只使用执行后的观测。
    actual = disturb(act[:, :2], ratio, angle)
    scene = lab.advance(opened, wall, push(actual, act[:, 2].long(), 16), 32)
    z, tails = plan_stage(models, scene, gpu, 2)
    c = finish(controllers[1], z)[3]["choice"]
    return lab.replay(op, wall, prefix(scene, tails), c)


def execute(models, controllers, op, wall, truth, commands, event, gpu, history=False):
    # 只合并相同开场、完全相同的指令及出手时刻。不合并不同故障的结果。
    n, groups = commands.shape[:2]
    ids = torch.arange(n)[:, None, None].expand(n, groups, 1)
    key = torch.cat([ids, commands], -1).flatten(0, 1)
    unique_rows, inverse = torch.unique(key, dim=0, return_inverse=True)
    modes = []
    for broken in ((False,) if history else (False, True)):
        results = []
        for block in unique_rows.split(384):
            j = block[:, 0].long()
            inputs = tuple(z[j] for z in op)
            w = wall[j]
            ratio = event[1][j] if broken else torch.ones(len(j))
            angle = event[2][j] if broken else torch.zeros(len(j))
            log = play(models, controllers, inputs, w, lab.opening(inputs, w), block[:, 1:], ratio, angle, gpu)
            y = lab.evaluate_route(inputs, w, log, truth[j])
            tail = log["steps"][-1]
            results.append(dict(strict=y["strict"], hit=y["hit"], kind=y["kind"],
                                last=torch.cat([tail["action"], tail["at"][:, None]], 1)))
        modes.append({k: v[inverse].unflatten(0, (n, groups)) for k, v in join(results).items()})
    if history:
        modes.append(modes[0])
    return {k: torch.stack([x[k] for x in modes], 1) for k in modes[0]}
