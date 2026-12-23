"""第四十五课。先在第 16 帧选第二推，再从各自的相机画面重新决定末推。"""
import torch

import lesson44 as last
from experiment import RUNS
from lesson36 import centers
from lesson36_world import limit
from lesson40_plan import information
from lesson41_sense import draw
from lesson43_plan import forecast, history_events, plan
from lesson44_value import decide as finish

POLICIES = ("上课基线", "长期价值", "保留选择", "重错学习")
ROUTES = ("原探测", "跨时取证", "提前得分")
REPORT = RUNS / "lesson45.json"
WEIGHTS = RUNS / "lesson45_value.json"


def candidates(models, images, target, pos, vel, state, trace, reached, gpu):
    """只使用相机反推的状态。旧动作原样入围，两种新动作在同一等待窗内独立细搜。"""
    base = plan(models, images, target, pos, vel, state, trace, 3, 16, reached, gpu)
    n = len(pos)
    goal = centers(target)
    prob = state["prob"]
    pause, _ = draw(state, torch.arange(5)[None].expand_as(prob) == 4, 48)
    mix, _ = draw(state, torch.ones_like(prob, dtype=torch.bool), 48)
    walls = torch.cat([pause, mix], 1)
    jitter = torch.quasirandom.SobolEngine(1, scramble=True, seed=450).draw(96).flatten()
    walls[..., 0] += (~state["located"])[:, None]*(.4*jitter-.2)
    packed = history_events(trace, walls)
    small = packed[:, ::2].contiguous()
    delta = torch.quasirandom.SobolEngine(2, scramble=True, seed=451).draw(96)*2-1
    rim = limit(delta*2.5).expand(n, -1, -1)
    actions = torch.cat([rim, base["action"][:, None]], 1).repeat(1, 17, 1)
    side = (torch.arange(48) < 24).expand(n, -1)

    def scores(a):
        distance, pattern, reject, shrink = forecast(pos, vel, goal, small, a, 16, gpu, slots=17).unbind(-1)
        bits = pattern[..., :24].long()
        located = (bits != 0) | state["located"][:, None, None]
        proof = (reject[..., :24]*located).mean(-1)
        seen = located.float().mean(-1)
        early_late = (((bits & 3) > 0) & ((bits & 12) > 0)).float().mean(-1)
        gain = information(pattern, side)
        hit = (distance[..., 24:] <= 2.94).float().mean(-1)
        useful = proof+.14*gain+.14*shrink[..., :24].mean(-1)+.15*seen+.07*early_late
        return useful+.02*hit, hit+.62*useful

    for scale in (.18, .036):
        ranked = scores(actions)
        best = torch.cat([s.unflatten(1, (17, -1)).topk(3, dim=2).indices for s in ranked], 2)
        keep = actions.unflatten(1, (17, -1)).gather(2, best[..., None].expand(-1, -1, -1, 2))
        noise = delta[:12]*scale
        noise[0] = 0
        actions = limit((keep[:, :, :, None]+noise).reshape(n, -1, 2))
    ix = torch.stack([s.argmax(1) for s in scores(actions)], 1)
    act = torch.cat([base["action"][:, None], actions[torch.arange(n)[:, None], ix]], 1)
    wait = torch.cat([(base["at"]-16)[:, None], ix//(actions.size(1)//17)], 1)
    # 在同一批 96 个假想环境对入围动作做一次同口径估计。
    table = forecast(pos, vel, goal, packed, act.repeat(1, 17, 1), 16, gpu, slots=17)
    dist, pattern, reject, shrink = table[torch.arange(n)[:, None], wait*3+torch.arange(3)].unbind(-1)
    bits = pattern[..., :48].long()
    located = (bits > 0) | state["located"][:, None, None]
    gain = information(pattern, (torch.arange(96) < 48).expand(n, -1))
    r = torch.stack([(reject[..., :48]*located).mean(-1), shrink[..., :48].mean(-1),
                     located.float().mean(-1), gain, information(pattern, walls[..., 3] < 0),
                     (dist[..., 48:] <= 2.94).float().mean(-1), (dist[..., :48] <= 2.94).float().mean(-1),
                     (dist[..., 48:].mean(-1)/20).clamp_max(1), wait/16,
                     act[..., 0].abs()/1.4, act[..., 1].abs()/1.4,
                     *[((bits & flag) > 0).float().mean(-1) for flag in (1, 2, 4, 8)]], -1)
    context = torch.cat([prob, state["located"][:, None], reached[:, None], pos/32, vel/2, goal/32], 1)
    steps = [dict(action=act[:, i], at=16+wait[:, i], gain=gain[:, i], decided=16,
                  stop=torch.zeros_like(reached)) for i in range(3)]
    steps[0] = base
    return dict(routes=r, context=context), steps


@torch.no_grad()
def prepare(models, op, wall, gpu=None):
    scene = last.opening(op, wall)
    x, steps = candidates(models, *last.second_inputs(scene), gpu)
    return x, steps, scene


@torch.no_grad()
def branch(models, net, op, wall, scene, step, gpu, truth):
    x, prefix = last.follow(models, scene, wall, step, gpu)
    d = finish(net, x)[-1]
    logs = [last.replay(op, wall, prefix, j) for j in range(3)]
    y = last.referee(op, wall, truth, logs)
    c = d["choice"]
    selected = {k: v[torch.arange(len(c)), c] for k, v in y.items()}
    selected.update(last=c, lateRegret=selected.pop("regret"), available=y["strict"].any(1),
                    count=y["strict"].sum(1))
    return selected, (logs, d, y)


def outcomes(parts):
    y = {k: torch.stack([p[k] for p in parts], 1) for k in parts[0]}
    y["regret"] = y["reward"].amax(1, keepdim=True)-y["reward"]
    return y


def run_experiment(seed, world, goal):
    from lesson44_value import load as load_last
    from lesson45_value import decide, load

    models, terminal = last.interactive(), load_last()
    (p, v, _), wall = last.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    x, steps, scene = prepare(models, op, wall)
    decisions = decide(load(), x)[:len(POLICIES)]
    truth = torch.tensor([world])
    parts, forks = zip(*(branch(models, terminal, op, wall, scene, s, None, truth) for s in steps))
    y = outcomes(parts)
    alt = last.uniform(wall) if world == 4 else last.frozen(wall) if world else None
    plays = []
    for i, decision in enumerate(decisions):
        choice = int(decision["choice"][0])
        logs, final, labels = forks[choice]
        c = int(final["choice"][0])
        entry = last.describe43(logs[c], op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(last.grid_check(op, wall, logs[c])[0])
        routes = []
        for j, (records, _, _) in enumerate(forks):
            k = int(y["last"][0, j])
            r = records[k]
            routes.append(dict(name=ROUTES[j], next=last.ROUTES[k], path=r["path"][0].tolist(),
                               kind=int(r["kind"][0]), hitAt=int(r["hitAt"][0]),
                               actual=float(y["regret"][0, j]), available=bool(y["available"][0, j]),
                               strict=bool(y["strict"][0, j]),
                               **{key: float(decision[key][0, j]) for key in ("evidence", "hit", "options", "risk")}))
        reason = ("沿用上课第二推，表中网络预测仅供对照。",
                  "用第 80 帧的复核与进球结果学习第二推的价值。",
                  "同时考虑有多少种末推能通过，尽量给后面留余地。",
                  "把两次选择中可能错失严格通过的风险都算进去，重大错误在训练时获得六倍权重。")[i]
        entry["steps"][1].update(choice=choice, routes=routes, reason=reason+"选择「"+ROUTES[choice]+"」。")
        final_routes = [dict(name=last.ROUTES[j], evidence=float(final["evidence"][0, j]),
                             hit=float(final["hit"][0, j]), regret=float(final["regret"][0, j]),
                             actual=float(labels["regret"][0, j]), strict=bool(labels["strict"][0, j]),
                             hitAt=int(r["hitAt"][0]), kind=int(r["kind"][0]), path=r["path"][0].tolist())
                        for j, r in enumerate(logs)]
        entry["steps"][2].update(choice=c, routes=final_routes, weight=float(final["weight"][0]),
                                 reason="用本条球路的最新观察，交给上课的末推策略选择「"+last.ROUTES[c]+"」。")
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, past=last.history(p, v)[0].tolist(),
                wall=last.curves(wall[0]).tolist(), otherWall=last.curves(alt[0]).tolist() if world else [],
                plays=plays)
