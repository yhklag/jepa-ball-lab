"""第51课。先封存各组的前两次选择，再执行同一故障。从各自真实观察独立重算末推。"""
import torch

import lesson44 as lab
import lesson51_plan as plan
from lesson36 import centers
from lesson44_eval import N
from lesson46 import features, opening, plan_stage, proposals, second
from lesson50_world import disturb, disturbance, prefix


def push(a, delay, start):
    return dict(action=a, decided=start, at=start+delay, gain=torch.zeros(len(a)),
                stop=torch.zeros(len(a), dtype=torch.bool))


def observed(scene):
    return scene[2], scene[3], centers(scene[4]), scene[6][-1], scene[-1]


def unique(scene):
    # 只合并目标和历史观测一致的前缀。场地真值、未来扰动和评分都不参与规划。
    trace = torch.cat(scene[8], 1)
    key = torch.cat([scene[2], scene[3], centers(scene[4]), trace.flatten(1)], 1)
    rows, index = torch.unique(key, dim=0, return_inverse=True)
    reps = torch.arange(len(rows)).scatter_reduce(0, index, torch.arange(len(index)), "amin", include_self=False)
    return reps, index, trace


def chunk(fields, idx):
    pos, vel, goal, state, reached = fields
    info = {k: state[k][idx] for k in ("prob", "weights", "x", "located")}
    return pos[idx], vel[idx], goal[idx], info, reached[idx]


def join(rows):
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def first(op, initial, gpu, margin):
    # 六类挡板和故障副本共用同一开场决定。
    root = opening(op)
    pos, vel, target = root[2:5]
    starts = proposals(pos, vel, target)[1]
    old = torch.stack([s["action"] for s in starts], 1)[torch.arange(len(pos)), initial]
    result = [plan.opening(pos[ix], vel[ix], centers(target[ix]), old[ix], gpu, margin)
              for ix in torch.arange(len(pos)).split(48)]
    new, score, changed = (torch.cat(xs) for xs in zip(*result, strict=True))
    return old, new, score, changed


def recommend(models, tools, scene, gpu):
    # 换了首推，必须在新前缀上重新调用两个已有的控制器。
    x, actions = plan_stage(models, scene, gpu, 1)
    choice = second(tools[0][0], x)[3]["choice"]
    ids = tools[1](1, features(x), choice)[0][:, :2]
    return plan.gather(actions["action"], ids), plan.gather(actions["at"], ids)-16


def middle(scene, pair, when, gpu, threshold):
    reps, inv, trace = unique(scene)
    fields = observed(scene)
    assert torch.equal(pair, pair[reps[inv]]) and torch.equal(when, when[reps[inv]])
    output = [plan.middle(chunk(fields, ix), trace[ix], pair[ix], when[ix], gpu, threshold)
              for ix in reps.split(32)]
    return [{k: z[inv] for k, z in join(batch).items()} for batch in zip(*output, strict=True)]


def finish(scene, gpu):
    ids, inv, trace = unique(scene)
    fields = observed(scene)
    chosen = [plan.last(chunk(fields, ix), trace[ix], gpu) for ix in ids.split(32)]
    a, t, score = (torch.cat(xs)[inv] for xs in zip(*chosen, strict=True))
    return dict(action=a[:, None], at=48+t[:, None], gain=score[:, None])


def execute(op, wall, start, action, wait, ratio, angle, gpu):
    """故障只影响第二推的执行向量。零回执也消耗一推，不增加观察时间。"""
    root = opening(op)
    scene = lab.advance(root, wall, push(start, torch.zeros_like(wait), 0), 16)
    scene = lab.advance(scene, wall, push(disturb(action, ratio, angle), wait, 16), 32)
    tails = finish(scene, gpu)
    return lab.replay(op, wall, prefix(scene, tails), 0)


def compare(op, wall, truth, starts, actions, waits, ratio, angle, gpu, history):
    # 相同现场且三推之前的输入相同时，只做一次物理执行。不同现场不共用裁判结果。
    n, g = waits.shape
    rows = torch.arange(n)[:, None].expand(n, g)
    signature = torch.cat([rows[..., None], starts, actions, waits[..., None]], -1).flatten(0, 1)
    u, inv = torch.unique(signature, dim=0, return_inverse=True)
    ids = u[:, 0].long()
    outcomes = []
    for broken in ((False,) if history else (False, True)):
        parts = []
        for ix in torch.arange(len(ids)).split(256):
            j = ids[ix]
            inputs = tuple(z[j] for z in op)
            scale = ratio[j] if broken else torch.ones(len(ix))
            turn = angle[j] if broken else torch.zeros(len(ix))
            log = execute(inputs, wall[j], u[ix, 1:3], u[ix, 3:5], u[ix, 5].long(), scale, turn, gpu)
            y = lab.evaluate_route(inputs, wall[j], log, truth[j])
            parts.append(dict(strict=y["strict"], hit=y["hit"], kind=y["kind"],
                              tail=log["steps"][-1]["action"], at=log["steps"][-1]["at"]))
        outcomes.append({k: z[inv].unflatten(0, (n, g)) for k, z in join(parts).items()})
    if history:
        outcomes.append(outcomes[0])
    return {k: torch.stack([o[k] for o in outcomes], 1) for k in outcomes[0]}


@torch.no_grad()
def batch(models, tools, op, wall, truth, base, event, gpu, margin, threshold, history=False):
    # 先在每个独立开场决定首推。调用者按场地分块，第一块亦与其余块逐项核对。
    n = len(op[0])
    copies = len(wall)//n
    first_id = base["first"][:n]
    assert torch.equal(base["first"], first_id.repeat(copies))
    old, new, score, changed = first(op, first_id, gpu, margin)
    old, new = old.repeat(copies, 1), new.repeat(copies, 1)
    changed, score = changed.repeat(copies), score.repeat(copies, 1)
    full = tuple(x.repeat(copies, 1) for x in op)
    root = opening(full)
    def observe(a):
        return lab.advance(root, wall, push(a, torch.zeros(len(a), dtype=torch.long), 0), 16)
    ids = base["c1"][:, :2]
    pair = plan.gather(base["planned"], ids)
    when = plan.gather(base["at"], ids)-16
    before = middle(observe(old), pair, when, gpu, threshold)
    # 仅重新计算实际改变首推的现场。
    after = [{k: z.clone() for k, z in r.items()} for r in before]
    if changed.any():
        opened = opening(tuple(x[changed] for x in full))
        scene = lab.advance(opened, wall[changed], push(new[changed], when[changed, 0]*0, 0), 16)
        pair2, when2 = recommend(models, tools, scene, gpu)
        replanned = middle(scene, pair2, when2, gpu, threshold)
        for a, b in zip(after, replanned, strict=True):
            for k in a:
                a[k][changed] = b[k]

    options = before[:3]+after[2:]
    def table(key):
        return torch.stack([r[key] for r in options], 1)
    starts = torch.stack([old]*3+[new]*3, 1)
    actions, waits = table("action"), table("wait")
    fault, ratio, angle = event
    result = compare(full, wall, truth, starts, actions, waits, ratio, angle, gpu, history)
    return dict(**result, opens=torch.stack([changed & False]*3+[changed]*3, 1), scores=score,
                weak=table("weak"), generated=table("generated"), choice=table("choice"),
                starts=starts, actions=actions, at16=waits+16, projected=table("values"),
                fault=fault, old=base["old"], truth=truth)


@torch.no_grad()
def twins(models, tools, seed, source, data, gpu):
    """事后复盘两位控制器各自会怎样。只复核停顿题，不能参与选路。"""
    op, wall = lab.exam(N, seed, 4)
    pause = data["truth"] == 4
    start = data["starts"][pause, -1]
    changed = data["opens"][pause, -1]
    ids = source["c1"][pause, :2]
    pair = plan.gather(source["planned"][pause], ids)
    times = plan.gather(source["at"][pause], ids)-16
    if changed.any():
        root = opening(tuple(x[changed] for x in op))
        scene = lab.advance(root, wall[changed], push(start[changed], times[changed, 0]*0, 0), 16)
        pair[changed], times[changed] = recommend(models, tools, scene, gpu)
    _, ratio, angle = disturbance(N, seed)
    result = compare(op, wall, data["truth"][pause], start[:, None].expand(-1, 2, -1),
                     pair, times, ratio, angle, gpu, False)
    choice = data["choice"][pause, -2]
    rows = torch.arange(N)
    assert torch.equal(pair[rows, choice], data["actions"][pause, -2])
    for k in ("hit", "strict", "kind"):
        assert torch.equal(result[k][rows, :, choice], data[k][pause, :, -2]), k
    new = data["choice"][pause, -1] == 2
    same = ((data["actions"][pause, -1, None]-pair).norm(dim=-1) < 1e-4)
    assert not (new[:, None] & same & (times+16 == data["at16"][pause, -1, None])).any()
    return dict(pair=pair, times=times+16, strict=result["strict"], hit=result["hit"])
