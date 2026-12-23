"""第四十三课。先锁定动作和判断，再换板复核。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import centers
from lesson36_world import judge, limit
from lesson37 import interactive
from lesson40 import counterfactual, frozen, uniform
from lesson40_world import WORLDS, curves, exam, move
from lesson41 import verdict
from lesson41_eval import grid_check
from lesson41_sense import infer, locate, measure
from lesson42 import answer as previous_answer, describe as previous_description
from lesson42_plan import plan as previous_plan
from lesson42_search import search as previous_search
from lesson43_plan import POLICIES, plan
from lesson43_search import search
from physics import CONTEXT, render

REPORT = RUNS / "lesson43.json"


def answer(state, policy):
    if policy == 0:
        return previous_answer(dict(state, exists=state["exists42"]), 3)
    kind = verdict(state["prob"])
    possible = state["exists"] | state["exists42"] | ~state["located"]
    return torch.where((kind == 4) & possible, -1, kind)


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
            # 评测里的第 4 号策略仅撤销首推偏移，其余和第 2 号相同。
            inset = .25 if policy in (2, 3) else 0.
            near = torch.where(pos[:, 1] < 16, 10.+inset, 22.-inset)
            edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
            duration = (edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)
            first = limit(edge/duration-vel)
            s = dict(action=first, at=zero, decided=0,
                     gain=zero.float(), stop=zero.bool())
        elif policy < 2:
            old = dict(state, exists=state["exists42"], example=state["example42"])
            s = previous_plan(models, images, target, pos, vel, old, trace, 3, start, reached, gpu)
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
        old = previous_search(trace, state)
        state.update(exists42=old["exists"], example42=old["example"])
        state.update(search(trace, state))
        reads.append(state)
        images = camera[:, -CONTEXT:]
        reached = judge(torch.cat([trace[..., :2], pos[:, None]], 1)[:, 1:], centers(target))[0]
    track = torch.cat(paths, 1)
    hit, at = judge(track, goal)
    return dict(steps=steps, reads=reads, path=track, kind=answer(state, policy), hit=hit,
                hitAt=hit.long()*at, frames=torch.full_like(at, 80))


def describe(r, op, alt, policy):
    entry = previous_description(r, op, alt, 3)
    for step, raw in zip(entry["steps"][1:], r["steps"][1:], strict=True):
        if policy < 2:
            reason = "两组沿用上课的同一条轨迹，只有判断规则不同。"
        elif "value" not in raw:
            reason = "预演多种板长、速度和位置，优先选择能让整族匀速反例都解释不通的推力。"
        else:
            for key in ("evidence", "cost", "value"):
                step[key] = float(raw[key][0])
            if step["stop"]:
                reason = "取证收益低于进球机会损失的 20%，停止探测，改用进球方案。"
            else:
                reason = "取证收益不低于进球机会损失的 20%，保留探测方案。"
        step["reason"] = reason
    for read, state in zip(entry["reads"][1:], r["reads"], strict=True):
        kind = int(answer(state, policy)[0])
        text = "证据不足，暂缓判断。" if kind < 0 else f"暂选{WORLDS[kind]}。"
        if policy and kind < 0 and int(verdict(state["prob"])[0]) == 4:
            text = "停顿领先，仍无法排除匀速，暂缓判断。"
        elif kind == 4 and (state["exists"][0] or not read["located"]):
            text += "上课策略允许带着反例作答。"
        samples = state["rivals"][0]
        extra = []
        if read["located"] and samples[0, 3] != 0:
            # 选三条不同形状或速度的代表，避免重复展示同一个区间中点。
            chosen = [samples[0]]
            for row in samples[1:]:
                if all((row[1:4]-old[1:4]).abs().max() > .00001 for old in chosen):
                    chosen.append(row)
                    extra.append(curves(row).tolist())
                    if len(extra) == 3:
                        break
        else:
            read.update(example=None, exampleWall=[])
        read.update(kind=kind, detail=text, xrange=state["xrange"][0].tolist() if read["located"] else [],
                    exists=bool(state["exists"][0]), exists42=bool(state["exists42"][0]),
                    uncertain=bool(state["uncertain"][0]), rivalWalls=extra)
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
