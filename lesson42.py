"""第 42 课。连续反例只读取当时可见的球路；停止探测仍保留所有观察。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import centers, decide
from lesson36_world import judge, limit
from lesson37 import interactive
from lesson40 import counterfactual, frozen, uniform
from lesson40_world import WORLDS, curves, exam, move
from lesson41 import describe as previous_description, verdict
from lesson41_eval import grid_check
from lesson41_plan import plan as previous_plan
from lesson41_sense import infer, locate, measure
from lesson42_plan import POLICIES, plan
from lesson42_search import search
from physics import CONTEXT, render

REPORT = RUNS / "lesson42.json"


def answer(state, policy):
    prob = state["prob"]
    k = verdict(prob)
    if policy == 0:
        return k
    possible = state["exists"] | ~state["located"]
    return torch.where((k == 4) & possible & (prob[:, 4] < .68), -1, k)


@torch.no_grad()
def play(models, op, wall, policy, gpu=None):
    p, v, goal = op
    target = render(goal)
    images = render(history(p, v))
    xy = locate(images)
    pos, vel = xy[:, -1], (xy[:, -1]-xy[:, 0])/(CONTEXT-1)
    steps, reads, traces, paths = [], [], [], []
    zero = torch.zeros(len(p), dtype=torch.long)
    for start, count in ((0, 16), (16, 32), (48, 32)):
        if start == 0:
            if policy < 2:
                first = decide(models[0], models[2], images, target)
            else:
                near = torch.where(pos[:, 1] < 16, 10., 22.)
                edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
                duration = (edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)
                first = limit(edge/duration-vel)
            s = dict(action=first, at=zero, decided=0,
                     gain=zero.float(), stop=zero.bool())
        elif policy in (0, 1, 4):  # 第五组仅用于拆出首推改变带来的收益。
            s = previous_plan(models, images, target, pos, vel, state, 3, start, gpu)
            s["stop"] = zero.bool()
        else:
            s = plan(models, images, target, pos, vel, state, trace, policy, start, reached, gpu)
        act, delay = s["action"], s["at"]-start
        steps.append(s)
        path, v, _ = move(p, v, wall, start, count, act, delay)
        p = path[:, -1]
        paths.append(path)
        camera = render(path)
        pos, vel, events = measure(pos, vel, camera, act, delay)
        traces.append(events)
        trace = torch.cat(traces, 1)
        state = infer(trace, True)
        state.update(search(trace, state))
        reads.append(state)
        images = camera[:, -CONTEXT:]
        reached = judge(torch.cat([trace[..., :2], pos[:, None]], 1)[:, 1:], centers(target))[0]
    track = torch.cat(paths, 1)
    hit, at = judge(track, goal)
    return dict(steps=steps, reads=reads, path=track, kind=answer(state, policy), hit=hit,
                hitAt=hit.long()*at, frames=torch.full_like(at, 80))


def describe(r, op, alt, policy):
    # 共用上一课的轨迹、预测曲线和配对回放格式，替换挑战标记与证据解释。
    none = torch.tensor([-1])
    compatible = [dict(s, challenge=torch.tensor([False]), target=none, rival=none) for s in r["steps"]]
    entry = previous_description(dict(r, steps=compatible), op, alt)
    reads, steps = entry["reads"], entry["steps"]
    for step, raw in zip(steps, r["steps"], strict=True):
        for field in ("challenge", "target", "rival"):
            del step[field]
        step["stop"] = bool(raw["stop"][0])
        if not step["decided"]:
            reason = "先看开场四帧和目标图，由视觉策略选第一推。" if policy < 2 else "先试探较近的挡板端点，争取早些定位。"
            reads[0]["detail"] = reason
        elif policy < 2:
            reason = "沿用第四十一课的探测动作，连续搜索只影响判断。" if policy else "沿用第四十一课的探测动作和判断。"
        elif step["stop"]:
            reason = "判断达到停止条件。最后一段滑行。" if not step["executed"] else "判断达到停止条件。最后一推只考虑进球。"
        else:
            reason = "优先寻找能让停顿和匀速作出不同预测的球路，同时考虑进球。"
        step["reason"] = reason
    for read, state in zip(reads[1:], r["reads"], strict=True):
        kind = int(answer(state, policy)[0])
        possible = bool(state["exists"][0])
        example = state["example"][0]
        text = f"暂选{WORLDS[kind]}。" if kind >= 0 else "证据不足，暂缓判断。"
        if policy and int(verdict(state["prob"])[0]) == 4 and kind < 0:
            text = "停顿领先，但还不能排除匀速，且停顿权重未到 68%。"
        elif kind == 4 and (possible or not read["located"]):
            text += "仍不能排除匀速。"
        read.update(kind=kind, detail=text, intervals=state["intervals"][0],
                    example=float(example[3]) if possible else None,
                    exampleWall=curves(example).tolist() if possible else [])
    return entry


def run_experiment(seed, world, goal):
    models = interactive()
    (p, v, _), wall = exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    alt = uniform(wall) if world == 4 else frozen(wall) if world else None
    plays = []
    for i in range(len(POLICIES)):
        r = play(models, op, wall, i)
        entry = describe(r, op, alt, i)
        if world == 4:
            entry["rejectsGrid"] = bool(grid_check(op, wall, r)[0])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(),
                wall=curves(wall[0]).tolist(), otherWall=curves(alt[0]).tolist() if world else [], plays=plays)
