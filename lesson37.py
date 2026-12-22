"""第三十七课。隔离预测和执行，按时间顺序从画面重估状态及预测残差。"""
from functools import lru_cache

import torch

from experiment import RUNS
from lesson4 import decode, frozen_encoder
from lesson5 import history
from lesson5_world import ACTIONS
from lesson36 import WEIGHTS as ACTORS, centers, decide, load_team
from lesson36_world import INTERVAL, TURNS, advance, judge, scene
from lesson37_correct import MODES, correct, inspect
from lesson37_model import HORIZON, MAIN, WEIGHTS, restore
from physics import CONTEXT, render

POLICIES = ("第36课", "看预测再选", "加误差修正")
REPORT = RUNS / "lesson37.json"


def execute(p, v, push, world, frames):
    # 物理裁判只在动作锁定后执行。
    points = []
    v = v+push
    for _ in range(frames):
        p, v = advance(p, v, world)
        points.append(p)
    return torch.stack(points, 1), v


def choose(models, images, target, policy, belief):
    """三个控制器只接收图像和局内估计。重选组共用 65 个固定候选和第 36 课的提案。"""
    encoder, probe, actor, nets = models
    base = decide(encoder, actor, images, target)[:, None]
    if policy and belief is not None:
        actions = torch.cat([base, base.new_tensor(ACTIONS).expand(len(base), -1, -1)], 1)
    else:
        actions = base
    count = actions.size(1)
    z = encoder.encode(images).repeat_interleave(count, 0)
    candidates = actions.flatten(0, 1)
    parts = [nets[MAIN](past, impulse, INTERVAL)
             for past, impulse in zip(z.split(8192), candidates.split(8192))]
    nominal = decode(torch.cat(parts), probe).view(len(z)//count, count, INTERVAL, 2)
    planned = nominal
    if policy == 2 and belief is not None:
        planned = correct(nominal, images, actions, belief)
    distance = (planned-centers(target)[:, None, None]).norm(dim=-1)
    # 最好的一段连续三帧里，最远那帧离圈心多远？
    score = distance.unfold(-1, 3, 1).amax(-1).amin(-1)
    idx = torch.arange(len(base), device=images.device), score.argmin(1)
    return actions[idx], nominal[idx], planned[idx]


@torch.no_grad()
def control(models, opening, world, policy):
    p, v, goal = opening
    target = render(goal)
    images = render(history(p, v))
    belief = None
    paths, actions, plans, feedback = [], [], [], []
    for turn in range(TURNS):
        action, nominal, plan = choose(models, images, target, policy, belief)
        path, v = execute(p, v, action, world, INTERVAL)
        p = path[:, -1]
        paths.append(path)
        actions.append(action)
        plans.append(plan)
        if turn+1 < TURNS:
            seen = torch.cat([images[:, -1:], render(path)], 1)
            belief = inspect(seen, nominal, belief)
            feedback.append(belief)
            images = seen[:, -CONTEXT:]
    path = torch.cat(paths, 1)
    hit, frames = judge(path, goal)
    return dict(actions=torch.stack(actions, 1), path=path, hit=hit, frames=frames,
                plans=torch.stack(plans, 1), feedback=feedback)


@torch.no_grad()
def flight(models, opening, world):
    """冻结第一推动作。中途只看画面，不能通过不同动作改变考题。"""
    encoder, probe, actor, nets = models
    p, v, goal = opening
    images = render(history(p, v))
    action = decide(encoder, actor, images, render(goal))
    z = encoder.encode(images)
    forecasts = [decode(net(z, action), probe) for net in nets]
    # 先交卷，后按段观察。重看和修正组前十六帧共用原预测。
    nominal = forecasts[MAIN][:, :INTERVAL]
    reset, revised = [nominal], [nominal]
    paths, feedback = [], []
    belief = None
    zero = torch.zeros_like(action)
    for turn in range(HORIZON//INTERVAL):
        path, v = execute(p, v, action if not turn else zero, world, INTERVAL)
        p = path[:, -1]
        paths.append(path)
        if (turn+1)*INTERVAL < HORIZON:
            seen = torch.cat([images[:, -1:], render(path)], 1)
            belief = inspect(seen, nominal, belief)
            feedback.append(belief)
            images = seen[:, -CONTEXT:]
            nominal = decode(nets[MAIN](encoder.encode(images), zero, INTERVAL), probe)
            reset.append(nominal)
            revised.append(correct(nominal[:, None], images, zero[:, None], belief)[:, 0])
    return dict(action=action, path=torch.cat(paths, 1), forecasts=forecasts,
                reset=torch.cat(reset, 1), corrected=torch.cat(revised, 1), feedback=feedback)


def load_models(states, actors, device):
    encoder, probe = frozen_encoder()
    probe = {k: v.to(device) for k, v in probe.items()}
    actor = load_team(actors, device)[3]
    nets = [restore(state, i, device) for i, state in enumerate(states)]
    return encoder.to(device), probe, actor, nets


@lru_cache(maxsize=1)
def interactive():
    torch.set_num_threads(2)
    states = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["weights"][0]
    actors = torch.load(ACTORS, weights_only=True, map_location="cpu")[0]
    return load_models(states, actors, "cpu")


def describe(logs):
    result = []
    for i, row in enumerate(logs):
        k = int(row["kind"][0])
        x, y = row["params"][0].tolist()
        detail = ("没有足够证据改变规律", f"估计每帧加速度 ({x:+.3f}, {y:+.3f})",
                  f"估计每帧速度保留 {x:.1%}", f"碰撞点约 ({x:.1f}, {y:.1f})，上下各试探 6 格")[k]
        alarm = bool(row["alarm"][0])
        if k and not alarm:
            detail = "沿用上次估计。"+detail
        result.append(dict(at=(i+1)*INTERVAL, error=float(row["error"][0]), mode=MODES[k],
                           alarm=alarm, detail=detail))
    return result


def run_experiment(seed, world, goal):
    models = interactive()
    p, v, _ = scene(1, seed, world)
    opening = p, v, p.new_tensor([goal])
    f = flight(models, opening, world)
    single = {k: f[k][0].tolist() for k in ("action", "path", "reset", "corrected")}
    single.update(forecasts=[x[0].tolist() for x in f["forecasts"]], feedback=describe(f["feedback"]))
    plays = []
    for policy in range(len(POLICIES)):
        r = control(models, opening, world, policy)
        frames = int(r["frames"][0])
        pushes = (frames-1)//INTERVAL+1
        plays.append(dict(actions=r["actions"][0, :pushes].tolist(), hit=bool(r["hit"][0]),
                          frames=frames, plans=r["plans"][0, :pushes].tolist(),
                          path=r["path"][0, :frames].tolist(), feedback=describe(r["feedback"][:pushes-1])))
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(), flight=single, plays=plays)
