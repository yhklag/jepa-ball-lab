"""第四十四课。先根据相同的前 48 帧选路，再在隔离的模拟器副本里结算三条末推。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import centers
from lesson36_world import judge, limit
from lesson37 import interactive
from lesson40 import counterfactual, frozen, uniform
from lesson40_plan import information
from lesson40_world import WORLDS, curves, exam, move
from lesson41_eval import grid_check
from lesson41_sense import draw, infer, locate, measure
from lesson42_search import search as prior_search
from lesson43 import answer, describe as describe43
from lesson43_plan import forecast, history_events, plan
from lesson43_search import search
from physics import CONTEXT, render

POLICIES = ("上课基线", "学习价值", "动态权重", "后悔修正")
ROUTES = ("探测", "兼顾", "进球")
REPORT = RUNS / "lesson44.json"
WEIGHTS = RUNS / "lesson44_value.json"


def read(trace):
    state = infer(trace, True)
    state["exists42"] = prior_search(trace, state)["exists"]
    state.update(search(trace, state))
    return state


def refine(pos, vel, goal, packed, pool, reached, gpu, slots):
    # 在同一个 16 帧等待窗里比较粗、细两个时间网格。只给兼顾路线新增候选。
    n = len(pos)
    probe = pool["actions"][torch.arange(n), pool["probe"]]
    aim = pool["actions"][torch.arange(n), pool["aim"]]
    delta = torch.quasirandom.SobolEngine(2, scramble=True, seed=444).draw(128)*2-1
    coarse = limit(delta*1.4).expand(n, -1, -1)
    seeds = torch.cat([coarse, probe[:, None], aim[:, None]], 1)
    actions = seeds.repeat(1, slots, 1)
    small = packed[:, ::2].contiguous()
    def utility(a):
        dist, pattern, reject, _ = forecast(pos, vel, goal, small, a, 48, gpu, slots=slots).unbind(-1)
        gain = information(pattern, (torch.arange(48) < 24).expand(n, -1))
        passed = reject[..., :24].mean(-1)
        hit = (dist[..., 24:] < 2.96).float().mean(-1)
        return passed+.18*hit*(~reached)[:, None]+.13*gain
    for radius in (.16, .034):
        best = utility(actions).unflatten(1, (slots, -1)).topk(4, dim=2).indices
        keep = actions.unflatten(1, (slots, -1)).gather(2, best[..., None].expand(-1, -1, -1, 2))
        noise = delta[:14]*radius
        noise[0] = 0
        actions = limit((keep[:, :, :, None]+noise).reshape(n, -1, 2))
    winner = utility(actions).argmax(1)
    return actions[torch.arange(n), winner], (16//(slots-1))*(winner//(actions.size(1)//slots))


def options(models, images, target, pos, vel, state, trace, reached, gpu, slots):
    """只接触视觉轨迹和假设。上课原动作是两个端点，第三条路线重新平衡取证和命中。"""
    pool = plan(models, images, target, pos, vel, state, trace, 3, 48, reached, gpu, pool=True)
    actions = pool["actions"]
    n, count = len(pos), actions.size(1)//5
    prob = state["prob"]
    pause, _ = draw(state, torch.arange(5)[None].expand_as(prob) == 4, 48)
    mixture, _ = draw(state, torch.ones_like(prob, dtype=torch.bool), 48)
    walls = torch.cat([pause, mixture], 1)
    # 未定位时对各位置带作连续扰动，避免所有预演都正好落在三个整数位置上。
    jitter = torch.quasirandom.SobolEngine(1, scramble=True, seed=440).draw(96).flatten()
    walls[..., 0] += (~state["located"])[:, None]*(.4*jitter-.2)
    packed = history_events(trace, walls)
    table = forecast(pos, vel, centers(target), packed, actions, 48, gpu)
    distance, pattern, reject, shrink = table.unbind(-1)
    yes = reject[..., :48].mean(-1)
    scoring = ((distance[..., 48:] <= 2.96).float().mean(-1))
    scoring = torch.where(reached[:, None], 1., scoring)
    # 带有多种解释的碰撞模式即使排除了匀速，也未必能认出停顿。
    group = (torch.arange(96) < 48).expand(n, -1)
    gain = information(pattern, group)
    power = .7*yes+.3*pool["power"]
    balance = power+.32*scoring+.08*gain
    choices = torch.stack([pool["probe"], balance.argmax(1), pool["aim"]], 1)
    ix = torch.arange(n)[:, None], choices
    routes = dict(action=actions[ix], at=48+4*(choices//count), gain=pool["gain"][ix])
    path_features = torch.stack([yes[ix], scoring[ix], pool["power"][ix], pool["hit"][ix],
                                 pool["gain"][ix], gain[ix], shrink[ix][..., :48].mean(-1),
                                 (distance[ix][..., :48] <= 2.96).float().mean(-1)], -1)
    # 把精搜方案与原兼顾方案在相同的 96 个世界中重新比较。
    if slots:
        alt, wait = refine(pos, vel, centers(target), packed, pool, reached, gpu, slots)
        test = alt[:, None].expand(-1, slots, -1)
        val = forecast(pos, vel, centers(target), packed, test, 48, gpu, slots=slots)
        row = torch.arange(n)
        dist, events, ok, narrow = val[row, wait//(16//(slots-1))].unbind(-1)
        info = information(events[:, None], group)[:, 0]
        rate = torch.where(reached, 1., (dist[:, 48:] <= 2.96).float().mean(1))
        margin = ok[:, :48].mean(1)
        # 新旧路线均用同一套上课候选重算旧指标，避免因样本不同而泄露路线编号。
        old = forecast(pos, vel, centers(target), pool["packed"], test, 48, gpu, slots=slots)
        d, bits, rejected, _ = old[row, wait//(16//(slots-1))].unbind(-1)
        old_gain = information(bits[:, None], (torch.arange(64) < 32).expand(n, -1))[:, 0]
        match = (bits[:, :32, None] == bits[:, None]).float()
        quality = (match[..., :32].sum(-1)/match.sum(-1)*rejected[:, :32]).mean(1)
        old_hit = (d <= 2.9).float()
        chance = .5*old_hit.mean(-1)+.5*old_hit[:, :32].mean(-1)
        p_hit = (dist[:, :48] <= 2.96).float().mean(1)
        new = torch.stack([margin, rate, quality, chance*(~reached),
                           old_gain, info, narrow[:, :48].mean(1), p_hit], 1)
        # 原方案已经与两个端点重合时，优先保留另一种选择。
        same = (choices[:, 1:2] == choices[:, [0, 2]]).any(1)
        use = same | (.7*margin+.3*quality+.20*rate+.08*info >
                      power[row, choices[:, 1]]+.20*path_features[:, 1, 1]+.08*path_features[:, 1, 5])
        path_features[use, 1] = new[use]
        routes["action"][use, 1] = alt[use]
        routes["at"][use, 1] = 48+wait[use]
        routes["gain"][use, 1] = old_gain[use]
    facts = torch.stack([state["located"], state["exists"], reached,
                         state["encounters"].clamp_max(8)/8], 1)
    return routes, dict(routes=path_features, context=torch.cat([prob, facts], 1),
                        baseline=pool["stop"].long()*2)


@torch.no_grad()
def opening(op, wall):
    p, v, goal = op
    images, target = render(history(p, v)), render(goal)
    xy = locate(images)
    pos, vel = xy[:, -1], (xy[:, -1]-xy[:, 0])/(CONTEXT-1)
    zero = torch.zeros(len(p), dtype=torch.long)
    near = torch.where(pos[:, 1] < 16, 10.25, 21.75)
    edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
    duration = (edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)
    s = dict(action=limit(edge/duration-vel), at=zero, decided=0, gain=zero.float(), stop=zero.bool())
    return advance((p, v, pos, vel, target, [], [], [], []), wall, s, 16)


def advance(scene, wall, s, length):
    p, v, pos, vel, target, steps, reads, paths, traces = scene[:9]
    start = s["decided"]
    act, delay = s["action"], s["at"]-start
    path, v, _ = move(p, v, wall, start, length, act, delay)
    camera = render(path)
    pos, vel, events = measure(pos, vel, camera, act, delay)
    trace = torch.cat(traces+[events], 1)
    state = read(trace)
    reached = judge(torch.cat([trace[..., :2], pos[:, None]], 1)[:, 1:], centers(target))[0]
    return (path[:, -1], v, pos, vel, target, steps+[s], reads+[state], paths+[path],
            traces+[events], camera[:, -CONTEXT:], reached)


def second_inputs(scene):
    _, _, pos, vel, target, _, reads, _, traces, images, reached = scene
    return images, target, pos, vel, reads[0], traces[0], reached


@torch.no_grad()
def follow(models, scene, wall, s, gpu, slots=17):
    p, v, pos, vel, target, steps, reads, paths, traces, images, reached = advance(scene, wall, s, 32)
    trace = torch.cat(traces, 1)
    routes, inputs = options(models, images, target, pos, vel, reads[-1], trace, reached, gpu, slots)
    return inputs, (p, v, pos, vel, trace, routes, steps, reads, torch.cat(paths, 1))


@torch.no_grad()
def prepare(models, op, wall, gpu=None, slots=17):
    scene = opening(op, wall)
    images, target, pos, vel, state, trace, reached = second_inputs(scene)
    s = plan(models, images, target, pos, vel, state, trace, 3, 16, reached, gpu)
    return follow(models, scene, wall, s, gpu, slots)


@torch.no_grad()
def replay(op, wall, prefix, which):
    p, v, pos, vel, trace, routes, earlier, reads, track = prefix
    rows = torch.arange(len(p))
    s = {key: value[rows, which] for key, value in routes.items()}
    s.update(decided=48, stop=torch.as_tensor(which).expand(len(p)) == 2)
    action, delay = s["action"], s["at"]-48
    path, _, _ = move(p, v, wall, 48, 32, action, delay)
    _, _, events = measure(pos, vel, render(path), action, delay)
    end = read(torch.cat([trace, events], 1))
    track = torch.cat([track, path], 1)
    hit, at = judge(track, op[2])
    return dict(steps=earlier+[s], reads=reads+[end], path=track, kind=answer(end, 3),
                hit=hit, hitAt=hit.long()*at, frames=torch.full_like(at, 80))


def evaluate_route(op, wall, r, truth):
    end = r["reads"][-1]
    k = r["kind"]
    test = ((truth == 4) & (k == 4) & end["located"] & ~end["exists"] & ~end["exists42"])
    passed = torch.zeros_like(test)
    if test.any():
        # 固定动作与出手时刻，裁判只对仍可能严格通过的局做昂贵的 68 档重放。
        scene = tuple(x[test] for x in op)
        sub = dict(path=r["path"][test], frames=r["frames"][test],
                   steps=[dict(action=s["action"][test], at=s["at"][test], decided=s["decided"])
                          for s in r["steps"]])
        diff = counterfactual(scene, uniform(wall[test]), sub)[1]
        passed[test] = (diff > 0) & grid_check(scene, wall[test], sub)
    return dict(kind=k, hit=r["hit"], truth=truth, strict=passed)


def referee(op, wall, truth, logs):
    rows = [evaluate_route(op, wall, r, truth) for r in logs]
    y = {key: torch.stack([s[key] for s in rows], 1) for key in rows[0]}
    y["reward"] = .85*y["strict"].float()+.15*y["hit"].float()
    y["regret"] = y["reward"].amax(1, keepdim=True)-y["reward"]
    return y


def run_experiment(seed, world, goal):
    from lesson44_value import decide, load

    (p, v, _), wall = exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    x, prefix = prepare(interactive(), op, wall)
    decisions = decide(load(), x)
    logs = [replay(op, wall, prefix, j) for j in range(3)]
    y = referee(op, wall, torch.tensor([world]), logs)
    alt = uniform(wall) if world == 4 else frozen(wall) if world else None
    plays = []
    for i, decision in enumerate(decisions):
        choice = int(decision["choice"][0])
        entry = describe43(logs[choice], op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(grid_check(op, wall, logs[choice])[0])
        routes = [dict(name=name, evidence=float(decision["evidence"][0, j]),
                       hit=float(decision["hit"][0, j]), regret=float(decision["regret"][0, j]),
                       actual=float(y["regret"][0, j]), hitAt=int(r["hitAt"][0]),
                       kind=int(r["kind"][0]), strict=bool(y["strict"][0, j]),
                       path=r["path"][0].tolist()) for j, (name, r) in enumerate(zip(ROUTES, logs))]
        reason = ("沿用上课的固定门槛，只比较探测和进球。",
                  "用训练局学到的取证价值和进球概率，按固定比例打分。",
                  "估计这局还有多大机会通过复核，据此调整取证和进球的比重。",
                  "综合这局的取证机会和进球概率，再考虑选错路线可能付出的代价。")[i]
        entry["steps"][2].update(choice=choice, weight=float(decision["weight"][0]),
                                 reason=reason+"选择"+ROUTES[choice]+"路线。", routes=routes)
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(),
                wall=curves(wall[0]).tolist(), otherWall=curves(alt[0]).tolist() if world else [], plays=plays)
