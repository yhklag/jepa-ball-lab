"""第三十九课。每 16 帧可推一次或让球滑行，改变预算但不改变截止时间。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import decide as actor
from lesson36_world import INTERVAL, judge
from lesson37 import interactive
from lesson39_plan import POLICIES, TURNS, decide
from lesson39_sense import WORLDS, exam, read, update
from lesson39_world import move
from physics import CONTEXT, render

REPORT = RUNS / "lesson39.json"


@torch.no_grad()
def play(models, opening, wall, budget, policy, gpu=None, show=False):
    p, v, goal = opening
    target = render(goal)
    images = render(history(p, v))
    pos, vel = read(images)
    error = p.new_zeros(len(p), len(WORLDS)*12)
    left = torch.full_like(p[:, 0], budget, dtype=torch.long)
    paths, steps = [], []
    belief = None
    for turn in range(TURNS):
        start = turn*INTERVAL
        if turn == 0:
            action = actor(models[0], models[2], images, target)
            info = dict(action=action, entropy=left*0., value=left*0., price=left*0., probe=left < 0)
        else:
            info = decide(models, images, target, pos, vel, belief, left, turn, policy, gpu)
            if show:
                info["routes"] = move(pos[:, None], (vel+info["action"])[:, None],
                                      belief["walls"], start)[0]
        act = info["action"]
        info.update(left=left, belief=belief)
        steps.append(info)
        left = left-(act.norm(dim=-1) > 1e-6).long()
        # 真值只进入裁判。运动结束后给观测器的输入不包含碰撞反馈或场景号。
        path, v, _ = move(p, v+act, wall, start)
        paths.append(path)
        p = path[:, -1]
        if turn+1 < TURNS:
            frames = render(path)
            error, belief = update(error, pos, vel, act, frames, start, policy == 0)
            images = frames[:, -CONTEXT:]
            pos, vel = read(images)
    path = torch.cat(paths, 1)
    hit, frames = judge(path, goal)
    return dict(steps=steps, path=path, frames=frames, hit=hit)


def describe(r):
    frames = int(r["frames"][0])
    steps = []
    for i, s in enumerate(r["steps"]):
        if i*INTERVAL >= frames:
            break
        b = s["belief"]
        step = dict(at=i*INTERVAL, left=int(s["left"][0]), action=s["action"][0].tolist(),
                    probe=bool(s["probe"][0]), value=float(s["value"][0]), price=float(s["price"][0]),
                    entropy=float(s["entropy"][0]), prob=[], guess=[], kind=-1, alert=False, routes=[])
        if b is None:
            text = "首推由冻结的视觉策略给出，所有组动作相同。"
        else:
            k = int(b["kind"][0])
            step.update(kind=k, alert=bool(b["alert"][0]), prob=b["prob"][0].tolist(),
                        guess=b["guess"][0].tolist())
            text = "旧竖板解释出现矛盾。" if step["alert"] else "旧竖板尚未被排除。"
            text += f"目前权重最高的是{WORLDS[k]}。"
            if not step["left"]:
                text += "预算已用完，只能滑行。"
            elif step["probe"]:
                text += "预期信息改变了这次选择。"
            elif not bool(s["action"][0].any()):
                text += "保留推力，先滑行。"
            elif i == TURNS-1:
                text += "已无后续选择，获取信息不再加分。"
            else:
                text += "根据当前判断直接行动。"
            for route in s["routes"][0]:
                if all((route-r0).abs().max() > .15 for r0 in step["routes"]):
                    step["routes"].append(route)
                    if len(step["routes"]) == 3:
                        break
            step["routes"] = [route.tolist() for route in step["routes"]]
        steps.append(dict(step, detail=text))
    return dict(hit=bool(r["hit"][0]), frames=frames, path=r["path"][0, :frames].tolist(), steps=steps)


def run_experiment(seed, world, goal, budget):
    models = interactive()
    (p, v, _), wall = exam(1, seed, world)
    opening = p, v, p.new_tensor([goal])
    plays = [describe(play(models, opening, wall, budget, i, show=True)) for i in range(len(POLICIES))]
    return dict(seed=seed, world=world, budget=budget, goal=goal, past=history(p, v)[0].tolist(),
                wall=wall[0].tolist(), plays=plays)
