"""第54课。封存第16帧计划后才施加真实故障。"""
import torch

import lesson44 as lab
import lesson53_world as prev
from lesson44_eval import N, join
from lesson46 import frozen
from lesson50_world import disturbance
from lesson53_world import CAL, OLD, TRAIN, inputs

TEST = (54101, 54102, 54103)
CHECK = (54201, 54202, 54203)


@torch.no_grad()
def execute(models, controllers, op, wall, truth, pool, ratio, angle, gpu):
    """执行已经决定的指令。无推力的同一开场只需执行一次，仍然消耗第二推。"""
    n, k = pool.shape[:2]
    i, j = ((ratio[:, None] != 0) | (torch.arange(k) == 0)).nonzero(as_tuple=True)
    results = []
    for block in torch.arange(len(i)).split(384):
        row = i[block]
        start = tuple(z[row] for z in op)
        boards = wall[row]
        log = prev.base.play(models, controllers, start, boards, lab.opening(start, boards),
                             pool[row, j[block]], ratio[row], angle[row], gpu)
        verdict = lab.evaluate_route(start, boards, log, truth[row])
        results.append({key: verdict[key] for key in ("strict", "hit", "kind")})
    index = torch.zeros(n, k, dtype=torch.long)
    index[i, j] = 1
    lookup = index.flatten().cumsum(0).view(n, k)-1
    return {key: z[lookup] for key, z in join(results).items()}


def four(models, controllers, seed, pool, gpu):
    op, wall = inputs(seed, True)
    truth = torch.full((N,), 4)
    rows = []
    for mode in range(4):
        _, r, a = disturbance(N, seed, mode)
        rows.append(execute(models, controllers, op, wall, truth, pool, r, a, gpu))
    return {key: torch.stack([z[key] for z in rows], 1) for key in rows[0]}


def variants(pool):
    """围绕旧解和六个网络方向改变角度、力度与出手时间，构造十二条新指令。"""
    plan = prev.early
    # 六次微调旧解，另六次向网络提议的方向试探。
    u = plan.sample(12, 3, 540)*2-1
    source = torch.cat([pool[:, :1].expand(-1, 6, -1), pool[:, 1:]], 1)
    x, y, t = source.unbind(-1)
    angle = u[:, 0]*torch.tensor([.30]*6+[.75]*6)
    a = torch.stack([x*angle.cos()-y*angle.sin(), y*angle.cos()+x*angle.sin()], -1)
    a = plan.limit(a*(1.04+.36*u[:, 1:2]))
    at = (t+u[:, 2]*6).round().clamp(0, 16)
    return torch.cat([a, at[..., None]], -1)


def robust(v):
    normal, limited, _, turn = v.unbind(-1)
    return .35*normal+.40*limited+.10*turn+.15*torch.minimum(normal, limited)


def expand(fields, trace, pool, gpu):
    plan = prev.early
    extra = variants(pool)
    rows = torch.arange(len(pool))
    scores = []
    for ix in rows.split(16):
        pos, vel, goal, state, reached = prev.chunk(fields, ix)
        prior = torch.stack([(trace[ix, -1, :2]-goal).square().sum(-1), (pos-goal).square().sum(-1)], 1)
        boards = plan.hypotheses(state, trace[ix], len(ix), 12)
        actions, waits = plan.stress(extra[ix])
        table = plan.rollout(pos, vel, goal, boards, actions, waits, prior, gpu)
        v = plan.combine(plan.terminal(table, state, reached))[0]
        scores.append(robust(v))
    # 随机对照只用可见位置和目标作为随机种子。同一个画面不因故障或批次顺序而更换候选。
    key = (torch.cat([fields[0], fields[2]], 1)*100).round().long()
    seeds = key @ torch.tensor([1, 3201, 3201**2, 3201**3])
    rand = torch.tensor([torch.randint(12, (), generator=torch.Generator().manual_seed(s)) for s in seeds.tolist()])
    picked = torch.stack([rand, torch.cat(scores).argmax(1)], 1)
    return torch.cat([pool, extra[rows[:, None], picked]], 1)


def observe(models, controllers, seed, gpu):
    op, wall = inputs(seed, seed not in TEST+CHECK)
    d = prev.forecasts(models, controllers, op, wall, gpu, expand=expand)
    return dict(x=d["x"], pool=d["pool"])
