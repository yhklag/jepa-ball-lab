"""第三十八课。首推共用第 36 课视觉策略，第二、三推比较原控制器与几何规划器。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36_world import INTERVAL, TURNS, judge
from lesson37 import choose, interactive
from lesson37_correct import inspect
from lesson38_plan import plan
from lesson38_sense import infer, observe
from lesson38_world import exam, move
from physics import CONTEXT, render

REPORT = RUNS / "lesson38.json"
WORLDS = ("原挡板", "随机挡板")
POLICIES = ("第37课", "单一假设", "多种假设", "多假设＋探测", "多假设＋两步", "探测＋两步")


@torch.no_grad()
def play(models, opening, wall, policy, backend=None):
    p, v, goal = opening
    images = render(history(p, v))
    target = render(goal)
    old = None
    seen, estimates, steps, paths = [], [], [], []
    for turn in range(TURNS):
        if turn == 0 or policy == 0:
            action, nominal, route = choose(models, images, target, 2, old)
            info = dict(action=action, routes=route[:, None], old=old)
        else:
            state = infer(seen)
            estimates.append(state)
            info = plan(models, images, target, state, policy, turn, backend)
        steps.append(info)
        # 本局真实挡板只在这里进入裁判。相机只拍到球。
        path, v, _ = move(p, v+info["action"], wall)
        paths.append(path)
        p = path[:, -1]
        if turn+1 < TURNS:
            frames = torch.cat([images[:, -1:], render(path)], 1)
            if policy == 0:
                old = inspect(frames, nominal, old)
            else:
                seen.append(observe(frames))
            images = frames[:, -CONTEXT:]
    path = torch.cat(paths, 1)
    hit, frames = judge(path, goal)
    return dict(hit=hit, frames=frames, path=path, steps=steps, estimates=estimates)


def describe(play):
    frames = int(play["frames"][0])
    actions, steps = [], []
    for i, info in enumerate(play["steps"]):
        if i*INTERVAL >= frames:
            break
        actions.append(info["action"][0].tolist())
        step = dict(at=i*INTERVAL, walls=[], known=False, gain=0., probe=False)
        if i == 0:
            text = "各组共用同一视觉策略的第一推，还没有挡板证据。"
        elif "old" in info:
            if int(info["old"]["kind"][0]) == 3:
                x, y = info["old"]["params"][0].tolist()
                step.update(known=True, walls=[[x, y-6, y+6]])
                text = "第 37 课沿用碰撞点上下各 6 格的猜测。"
            else:
                text = "第 37 课没有识别出挡板。"
        else:
            state = play["estimates"][i-1]
            walls = info["walls"][0]
            known = bool(state["known"][0])
            step.update(known=known, walls=walls.tolist(), probe=bool(info["probe"][0]),
                        gain=float(info["gain"][0]) if i == 1 else 0.)
            a, b, c, d = state["bounds"][0].tolist()
            x = float(walls[:, 0].mean())
            if known:
                text = f"反弹提示横坐标约 {x:.1f}。上端 {a:.1f}～{b:.1f}，下端 {c:.1f}～{d:.1f}。"
            else:
                text = "尚未定位挡板，先保留多种横坐标和端点。"
            if len(walls) == 1:
                text = "只按平均挡板规划。"+text
            elif step["probe"]:
                text += "为区分反弹与穿过，改选了这一推。"
        routes = info["routes"][0]
        # 只展示差异最大的几条，避免重复的虚线盖住实测轨迹。
        sample = [routes[0]]
        for _ in range(2):
            dist = torch.stack([(routes-r).norm(dim=-1).amax(-1) for r in sample]).amin(0)
            if float(dist.max()) < .1:
                break
            sample.append(routes[dist.argmax()])
        step.update(detail=text, routes=[r.tolist() for r in sample])
        steps.append(step)
    return dict(actions=actions, steps=steps, hit=bool(play["hit"][0]), frames=frames,
                path=play["path"][0, :frames].tolist())


def run_experiment(seed, world, goal):
    models = interactive()
    (p, v, _), wall = exam(1, seed, world, "cpu")
    opening = p, v, p.new_tensor([goal])
    plays = [describe(play(models, opening, wall, i)) for i in range(len(POLICIES))]
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(),
                wall=wall[0].tolist(), plays=plays)
