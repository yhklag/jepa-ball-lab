"""按观测生成 2 × 3 × 3 的动作树。策略先选，再对子树独立重规划。"""
import torch

import lesson44 as last
import lesson45 as middle
from experiment import RUNS
from lesson44_value import decide as finish, load as load_last
from lesson45_value import decide as second, load as load_second
from lesson46_first import opening, proposals

POLICIES = ("上课基线", "主动首推", "联合规划", "信用分配")
NAMES = (("近端探测", "主动擦边"), middle.ROUTES, last.ROUTES)
REPORT = RUNS / "lesson46.json"
WEIGHTS = RUNS / "lesson46_value.json"


def frozen():
    return load_second(), load_last()


def stack(records):
    return {k: torch.stack([r[k] for r in records], 1) for k in records[0]}


def plan_stage(models, scene, gpu, stage):
    """仅合并当前前缀下完全相同的相机轨迹与历史动作，逐局展开后再预测和计分。"""
    _, _, pos, vel, target, steps, reads, _, traces, images, reached = scene
    trace = torch.cat(traces, 1)
    actions = torch.cat([torch.cat([s["action"], s["at"][:, None]], 1) for s in steps], 1)
    key = torch.cat([pos, vel, last.centers(target), actions, trace.flatten(1)], 1)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    representatives = torch.arange(len(pos)).scatter_reduce(0, inv, torch.arange(len(pos)),
                                                           reduce="amin", include_self=False)
    reps = representatives[:int(inv.max())+1]
    assert torch.equal(target[reps[inv]], target) and torch.equal(images[reps[inv]], images)
    records = []
    for ix in reps.split(128):
        state = {k: v[ix] for k, v in reads[-1].items() if torch.is_tensor(v)}
        args = models, images[ix], target[ix], pos[ix], vel[ix], state, trace[ix], reached[ix], gpu
        if stage == 1:
            x, candidates = middle.candidates(*args)
            routes = {k: torch.stack([s[k] for s in candidates], 1) for k in ("action", "at", "gain")}
        else:
            routes, x = last.options(*args, 17)
        records.append((x, routes))

    def expand(items):
        return {k: torch.cat([r[k] for r in items])[inv] for k in items[0]}
    a, b = zip(*records, strict=True)
    return expand(a), expand(b)


def pick(routes, j):
    out = {k: v[:, j] for k, v in routes.items()}
    return dict(**out, decided=16, stop=torch.zeros_like(out["at"], dtype=torch.bool))


def features(x):
    return torch.cat([x["routes"], x["context"][:, None].expand(-1, 3, -1)], -1)


@torch.no_grad()
def tree(models, controllers, op, wall, truth, gpu=None, policy=None, detail=False, track_options=False):
    """policy(stage, features, old_choice) 只接收当前信息。无策略时收集离线训练数据。"""
    root = opening(op)
    x0, starts = proposals(*root[2:5])
    out = dict(x0=x0, truth=truth)
    if policy:
        out["c0"], out["v0"] = policy(0, x0, torch.zeros_like(truth))
    first, logs = [], []
    for start in starts:
        opened = last.advance(root, wall, start, 16)
        x, routes = plan_stage(models, opened, gpu, 1)
        b1 = second(controllers[0], x)[3]["choice"]
        a = dict(x1=features(x), b1=b1, located=opened[6][0]["located"])
        if track_options:
            # 第49课统计不同的第二推，同一时刻同一向量只计一次。
            key = torch.cat([routes["action"], routes["at"][..., None]], -1)
            equal = (key[:, :, None] == key[:, None, :]).all(-1)
            a["unique1"] = ~equal.tril(-1).any(-1)
        if policy:
            a["c1"], a["v1"] = policy(1, a["x1"], b1)
        children, branches = [], []
        for j in range(3):
            scene = last.advance(opened, wall, pick(routes, j), 32)
            z, tails = plan_stage(models, scene, gpu, 2)
            b2 = finish(controllers[1], z)[3]["choice"]
            child = dict(x2=features(z), b2=b2)
            if policy:
                child["c2"], child["v2"] = policy(2, child["x2"], b2)
            p, v, pos, vel, _, steps, reads, paths, traces = scene[:9]
            prefix = p, v, pos, vel, torch.cat(traces, 1), tails, steps, reads, torch.cat(paths, 1)
            ends = [last.replay(op, wall, prefix, k) for k in range(3)]
            y = last.referee(op, wall, truth, ends)
            child.update({k: y[k] for k in ("kind", "hit", "strict")})
            children.append(child)
            if detail:
                branches.append(ends)
        first.append(dict(**a, **stack(children)))
        if detail:
            logs.append(branches)
    out.update(stack(first))
    return (out, logs) if detail else out


def run_experiment(seed, world, goal):
    from lesson46_report import evaluate
    from lesson46_value import load

    (p, v, _), wall = last.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    data, logs = tree(last.interactive(), frozen(), op, wall, torch.tensor([world]),
                      policy=load(), detail=True)
    data["same"] = torch.zeros(1, 2, dtype=torch.bool)  # 互动单局不参与成对统计
    alt = last.uniform(wall) if world == 4 else last.frozen(wall) if world else None
    plays = []
    for i, result in enumerate(evaluate(data)):
        a, b, c = result["choice"][0].tolist()
        chosen = logs[a][b][c]
        entry = last.describe43(chosen, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(last.grid_check(op, wall, chosen)[0])
        for stage, step in enumerate(entry["steps"]):
            scores = data[f"v{stage}"][(0, *(a, b)[:stage])]
            routes = []
            for j, name in enumerate(NAMES[stage]):
                f = j if stage == 0 else a
                s = j if stage == 1 else int(data["c1"][0, f, i])
                t = j if stage == 2 else int(data["c2"][0, f, s, i])
                r = logs[f][s][t]
                following = [NAMES[k][action] for k, action in enumerate((f, s, t)) if k > stage]
                routes.append(dict(name=name, score=float(scores[j, i]), path=r["path"][0].tolist(),
                                   actual=float(result["alternatives"][stage][0, j]),
                                   next=" → ".join(following), hitAt=int(r["hitAt"][0]), kind=int(r["kind"][0]),
                                   strict=bool(data["strict"][0, f, s, t])))
            if not i or (i == 1 and stage):
                reason = ("沿用上课的近端探测。", "用上课第二推网络选择路线。", "用上课末推策略完成任务。")[stage]
            elif i == 1:
                reason = "比较假想挡板。分数表示预期能让停顿和近速匀速产生不同碰撞结果的比例。"
            else:
                reason = ("比较各方案在后续重新规划后的预计终局收益。" if i == 2 else
                          "结合预期终局收益差与网络学习的相对贡献，预估这一步值多少分。")
                reason += "决策分含校准偏好，用于排序。"
            step.update(choice=(a, b, c)[stage], routes=routes, credit=float(result["credit"][0, stage]),
                        reason=reason)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, at=0, past=last.history(p, v)[0].tolist(),
                wall=last.curves(wall[0]).tolist(), otherWall=last.curves(alt[0]).tolist() if world else [],
                plays=plays)
