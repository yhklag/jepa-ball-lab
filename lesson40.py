"""第 40 课。首推共享，16、48 帧各锁定一次推力和时刻，命中后停止计分与取证。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import decide
from lesson36_world import judge
from lesson37 import interactive
from lesson39_sense import read
from lesson40_filter import assess, bank, observe
from lesson40_plan import POLICIES, plan
from lesson40_world import WORLDS, curves, exam, move
from physics import CONTEXT, render

REPORT = RUNS / "lesson40.json"


@torch.no_grad()
def play(models, opening, wall, policy, gpu=None, legacy=False):
    p, v, goal = opening
    target = render(goal)
    images = render(history(p, v))
    prior = bank(policy >= 3, legacy)
    logw = prior[2].expand(len(p), -1)
    paths, steps, reads = [], [], []
    for start, count in ((0, 16), (16, 32), (48, 32)):
        pos, vel = read(images)
        if not start:
            action = decide(models[0], models[2], images, target)
            delay = torch.zeros(len(p), dtype=torch.long)
            gain = torch.zeros(len(p))
        else:
            action, delay, gain = plan(models, images, target, pos, vel, prior, logw, policy, start, gpu)
        steps.append(dict(action=action, at=start+delay, decided=start, gain=gain))
        # 真实挡板、出题状态与碰撞标志均不交给规划或更新函数。
        path, v, _ = move(p, v, wall, start, count, action, delay)
        paths.append(path)
        p = path[:, -1]
        track = torch.cat(paths, 1)
        hit, frames = judge(track, goal)
        camera = render(path)
        logw = observe(logw, prior[0], pos, vel, action, delay, start, camera, (frames-start).clamp_min(0))
        prob, kind = assess(logw.softmax(1), prior[1], policy == 4)
        reads.append(dict(at=frames, prob=prob, kind=kind, weights=logw))
        images = camera[:, -CONTEXT:]
    return dict(steps=steps, reads=reads, hit=hit, frames=frames, path=track, kind=kind)


def describe(r, policy):
    end = int(r["frames"][0])
    steps, reads = [], [dict(at=0, prob=[], kind=-1, curves=[], detail="首推由冻结的视觉策略决定。")]
    walls, types, _ = bank(policy >= 3, False)
    for step, evidence in zip(r["steps"], r["reads"], strict=True):
        if step["decided"] >= end:
            break
        at = int(step["at"][0])
        act = step["action"][0]
        steps.append(dict(at=at, decided=step["decided"], action=act.tolist(), gain=float(step["gain"][0]),
                          executed=at < end and bool(act.norm() > 1e-6)))
        prob = evidence["prob"][0]
        scores = evidence["weights"][0]
        guesses = []
        for j in prob.argsort(descending=True).tolist():
            if prob[j] > .001:
                best = scores.masked_fill(types != j, -torch.inf).argmax()
                guesses.append(dict(kind=j, wall=curves(walls[best]).tolist()))
        k = int(evidence["kind"][0])
        text = "动静权重都不足七成，暂缓判断。" if k < 0 else f"当前判断为{WORLDS[k]}。"
        text += "仅考虑静止与匀速。" if policy < 3 else "同时检验往复与停顿。"
        reads.append(dict(at=int(evidence["at"][0]), kind=k, prob=prob.tolist(), curves=guesses, detail=text))
    return dict(hit=bool(r["hit"][0]), frames=end, path=r["path"][0, :end].tolist(),
                steps=steps, reads=reads, kind=int(r["kind"][0]))


def frozen(wall):
    other = wall.clone()
    other[:, 3] = 0
    return other


def uniform(wall):
    """将停顿改为同方向的匀速运动。速度取全程平均值，限在匀速试题范围。"""
    alt = frozen(wall)
    alt[:, 4:6] = 81
    alt[:, 6] = 0
    displacement = curves(wall)[:, -1, 1]-wall[:, 1]
    alt[:, 3] = displacement.sign()*(displacement.abs()/80).clamp(.062, .095)
    return alt


def counterfactual(op, alt, r):
    """原动作原时刻重放，用替代挡板检验轨迹。忽略真实结算后的差异。"""
    p, v, _ = op
    paths = []
    for step, count in zip(r["steps"], (16, 32, 32), strict=True):
        start = step["decided"]
        path, v, _ = move(p, v, alt, start, count, step["action"], step["at"]-start)
        p = path[:, -1]
        paths.append(path)
    track = torch.cat(paths, 1)
    visible = torch.arange(track.size(1)) < r["frames"][:, None]
    diff = ((track-r["path"]).abs().amax(-1) > 1e-5) & visible
    first = torch.where(diff.any(1), diff.int().argmax(1)+1, 0)
    return track, first


def run_experiment(seed, world, goal):
    models = interactive()
    (p, v, _), wall = exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    plays = []
    for i in range(len(POLICIES)):
        r = play(models, op, wall, i)
        entry = describe(r, i)
        if world:
            alternate = uniform(wall) if world == 4 else frozen(wall)
            path, first = counterfactual(op, alternate, r)
            entry.update(alternate=path[0, :entry["frames"]].tolist(), difference=int(first[0]))
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(),
                wall=curves(wall[0]).tolist(), plays=plays)
