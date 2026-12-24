"""第53课。只用第16帧可见信息提出七条指令。实际故障和终局标签只交给执行与裁判。"""
import json

import torch

import lesson44 as lab
import lesson52_plan as early
import lesson52_world as base
from lesson44_eval import N, bundle
from lesson46 import frozen
from lesson50_world import disturbance
from lesson51_world import chunk, join, observed
from lesson52 import NETWORK

TRAIN = (53031, 53032, 53033, 53034)
CAL = (53011, 53012)
TEST = (53101, 53102, 53103)
CHECK = (53201, 53202, 53203)
OLD = (45101, 45102, 45103)


def inputs(seed, pause_only):
    op, walls, _ = bundle(N, seed)
    if pause_only:
        return op, walls[4*N:5*N]
    return tuple(z.repeat(6, 1) for z in op), walls


def proposals(x):
    model = json.loads(NETWORK.read_text("utf8"))
    old = torch.cat([x[:, :2], (16*x[:, 2:3]).round()], 1)
    return torch.cat([old[:, None], base.net.generate(model, x)], 1)


def outcomes(models, controllers, op, wall, truth, pool, event, gpu, *, normal_only=False):
    """执行完整旧末推控制器。完全失效的第二推向量为零，停止时间和推力预算不变。"""
    n, k = pool.shape[:2]
    rows = torch.arange(n).repeat_interleave(k)
    modes = []
    for broken in ([False] if normal_only else [False, True]):
        use = torch.arange(len(rows))
        if broken:
            use = use[(event[0][rows] != 2) | (use % k == 0)]
        records = []
        for block in use.split(384):
            j = rows[block]
            commands = pool[j, block % k]
            start = tuple(v[j] for v in op)
            board = wall[j]
            r = event[1][j] if broken else torch.ones(len(j))
            angle = event[2][j] if broken else torch.zeros(len(j))
            log = base.play(models, controllers, start, board, lab.opening(start, board), commands, r, angle, gpu)
            result = lab.evaluate_route(start, board, log, truth[j])
            records.append({key: result[key] for key in ("strict", "hit", "kind")})
        # 所有完全失效的指令最终都没有施加冲量，复用同一结果。
        lookup = torch.zeros_like(rows)
        lookup[use] = 1
        restore = lookup.cumsum(0)-1
        modes.append({key: a[restore].view(n, k) for key, a in join(records).items()})
    return {key: torch.stack([m[key] for m in modes], 1) for key in modes[0]}


@torch.no_grad()
def labels(models, controllers, seed, gpu):
    op, wall = inputs(seed, True)
    _, x, _, inverse, _ = base.prepare(models, controllers, op, wall, gpu)
    pool = proposals(x)[inverse]
    event = disturbance(N, seed)
    y = outcomes(models, controllers, op, wall, torch.full((N,), 4), pool, event, gpu)
    return dict(pool=pool, fault=event[0], **y)


def project(fields, trace, pool, gpu):
    """两种末推在相同预演上对照。简化组依第52课规则，在相同碰撞记录上共用模板。"""
    pos, vel, goal, state, reached = fields
    prior = torch.stack([(trace[:, -1, :2]-goal).square().sum(-1), (pos-goal).square().sum(-1)], 1)
    packed = early.hypotheses(state, trace, len(pool), 24)
    a, t = early.stress(pool)
    table = early.rollout(pos, vel, goal, packed, a, t, prior, gpu)
    scores, total = early.combine(early.terminal(table, state, reached))
    del table
    # 用后验的两个分位点分别代表正常、限幅。候选共享这些假设，和出题随机数无关。
    a = (pool[:, :, None, :2]*pos.new_tensor([1., .525])[None, None, :, None]).flatten(1, 2)
    t = pool[:, :, 2].long().repeat_interleave(2, 1)
    table = early.rollout(pos, vel, goal, packed, a, t, prior, gpu)
    dist, bits, reject, _, _ = table.unbind(-1)
    seen = (bits[..., :24] > 0) | state["located"][:, None, None, None]
    rate = (state["prob"][:, 4]/.13).clamp_max(1)[:, None, None, None]
    hit = (dist[..., 24:] <= 3.) | reached[:, None, None, None]
    z = torch.cat([.85*rate*reject[..., :24]*seen, .15*hit], -1)
    signature = bits.long() & 15
    totals = z.new_zeros((*z.shape[:-1], 16)).scatter_add_(-1, signature, z)
    return dict(total=total, scores=scores, template=totals.argmax(2), boards=packed[:, [6, 17], :7])


def imagined(opened, rows, wall, command, template, models, controllers, gpu):
    """只复制相机估计、已观测轨迹和已知动作。这里的 wall 是假想挡板。"""
    pos, vel, target = (v[rows] for v in opened[2:5])
    goal = lab.centers(target)
    trace = opened[8][0][rows]
    path = torch.cat([trace[:, 1:, :2], pos[:, None]], 1)
    first = {k: v[rows] if torch.is_tensor(v) else v for k, v in opened[5][0].items()}
    scene = (pos, vel, pos, vel, target, [first], [], [path], [trace])
    s = base.push(command[:, :2], command[:, 2].long(), 16)
    scene = lab.advance(scene, wall, s, 32)
    # 与实际执行逐行复用同一末推算法和权重。
    z, tails = base.plan_stage(models, scene, gpu, 2)
    c = base.finish(controllers[1], z)[3]["choice"]
    rows = torch.arange(len(c))
    op = (pos, vel, goal)
    real = lab.replay(op, wall, base.prefix(scene, tails), c)
    hit = scene[8][-1][..., 5].view(len(c), 4, 8).any(-1)
    pattern = (hit.long()*torch.tensor([1, 2, 4, 8])).sum(1)
    j = template[rows, pattern]
    a, at = early.templates(pos)
    lag = at[rows, j]
    direct = early.limit((goal-scene[2])/(-lag[:, None]).clamp_min(1)-scene[3])
    action = torch.where((lag < 0)[:, None], direct, a[rows, j])
    old = dict(action=action[:, None], at=48+lag.clamp_min(0)[:, None], gain=pos.new_zeros(len(pos), 1))
    proxy = lab.replay(op, wall, base.prefix(scene, old), 0)

    def estimate(log):
        # 停顿结论已经过两轮连续反例检查。68档精确重放仅留给真正执行后的裁判。
        return .85*(log["kind"] == 4)+.15*log["hit"]

    end = real["reads"][-1]
    extra = torch.stack([end["prob"][:, 4], end["located"], end["exists"], real["hit"],
                         (real["steps"][-1]["action"]-action).norm(dim=1)/2.8], 1)
    return dict(exact=estimate(real), proxy=estimate(proxy), extra=extra, terminal=z["routes"][rows, c])


@torch.no_grad()
def forecasts(models, controllers, op, wall, gpu, *, recorded=None, expand=None):
    opened, x, reps, inv, trace = base.prepare(models, controllers, op, wall, gpu)
    pool = proposals(x)
    if recorded is not None:
        # 第52课限幅原题用当时实际发出的浮点指令，防止重新分批的舍入误差影响擦边碰撞。
        torch.testing.assert_close(pool[inv], recorded, rtol=0, atol=1e-5)
        pool = recorded[reps]
    fields = observed(opened)
    if expand is not None:
        pool = expand(chunk(fields, reps), trace[reps], pool, gpu)
    k = pool.size(1)
    info = join([project(chunk(fields, reps[ix]), trace[reps[ix]], pool[ix], gpu)
                 for ix in torch.arange(len(x)).split(24)])
    ids = torch.arange(len(x)).repeat_interleave(2*k)
    candidate = torch.arange(len(ids))//2 % k
    weather = torch.arange(len(ids)) % 2
    rollout = []
    for ix in torch.arange(len(ids)).split(256):
        p, a, f = ids[ix], candidate[ix], weather[ix]
        command = pool[p, a].clone()
        command[:, :2] *= torch.where(f == 0, 1., .525)[:, None]
        rollout.append(imagined(opened, reps[p], info["boards"][p, f], command,
                                info["template"][p, 2*a+f], models, controllers, gpu))
    r = {name: v.unflatten(0, (len(x), k, 2)) for name, v in join(rollout).items()}
    # 两个场景同分时才用原评分打破并列。
    total = info["total"]
    matched = r["exact"].mean(2)+.001*total
    proxy = r["proxy"].mean(2)+.001*total
    command = pool/pool.new_tensor([1.4, 1.4, 16.])
    features = torch.cat([x[:, None, :16].expand(-1, k, -1), command, command-command[:, :1],
                          (torch.arange(k) == 0).float()[None, :, None].expand(len(x), -1, -1),
                          info["scores"], total[..., None], r["exact"], r["proxy"],
                          r["extra"].flatten(2), r["terminal"].mean(2)], 2)
    result = dict(x=features, pool=pool, base=total, matched=matched, proxy=proxy,
                  preview=r["exact"], simple=r["proxy"])
    return {k: v[inv] for k, v in result.items()}
