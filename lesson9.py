"""第九课。冻结 JEPA，用最近的视觉读数估计重力，再修正候选轨迹。"""

import json

import torch

from experiment import RUNS, errors, numbers
from lesson4 import decode
from lesson5 import history, imagine
from lesson5_world import ACTIONS, TARGET_RADIUS
from lesson6 import step
from lesson7 import decide, models, questions, rank
from physics import FUTURE, render

N, TEST_SEED = 512, 93001
CONDITIONS = [(0., 4), (.1, 4), (.2, 4), (.3, 4), (.2, 6), (.2, 8)]


def estimate(y):
    """拟合 y = a + bt + gt²/2。等间隔的 t 居中后，二次项与一次项正交。"""
    t = torch.arange(y.shape[1], dtype=y.dtype) - (y.shape[1] - 1) / 2
    q = t.square() - t.square().mean()
    return (2 * (q * y).sum(1) / q.square().sum()).clamp(0., .4)


def correct(paths, gravity_hat):
    """在解码后的每条候选轨迹上加同一垂直残差，保留五个成员的分歧。"""
    k = torch.arange(1, paths.shape[-2] + 1, dtype=paths.dtype)
    # 四帧的平均速度约比末速小 g。未来 k 步还将累积 g*k*(k+1)/2。
    offset = gravity_hat[:, None] * k * (k + 3) / 2
    adjusted = paths.clone()
    adjusted[..., 1] += offset[:, None, None, :]
    return adjusted


def replan(images, goals):
    """只读 +4 到 +8 的五张图和目标；预测器沿用最近四帧。"""
    encoder, nets, probe = models()
    features = encoder.encode(images)
    y = decode(features, probe)[..., 1]
    estimates = torch.stack([estimate(y[:, :n]) for n in (3, 4, 5)], 1)
    actions = torch.tensor(ACTIONS)
    raw = torch.stack([imagine(net, features[:, 1:], actions, probe)[:, :, :4]
                       for net in nets], dim=2)
    adapted = correct(raw, estimates[:, -1])
    ix = torch.arange(len(goals))
    chosen = []
    for candidates in (raw, adapted):
        ids, _, _ = rank(candidates[:, :, :, -1], goals, 1.)
        chosen.append(dict(ids=ids, forecast=candidates[ix, ids].mean(1)))
    # 固定原动作，单独检验修改预测本身的作用。
    revised = adapted[ix, chosen[0]["ids"]].mean(1)
    return dict(y=y, estimates=estimates, fixed=chosen[0], adaptive=chosen[1], revised=revised)


def advance(pos, vel, action, gravity, start, onset):
    """物理执行器才知道重力大小和开始帧，每次前进四帧。"""
    vel = vel + action
    acc = vel.new_tensor([0., gravity])
    path = []
    for t in range(start, start + 4):
        if t >= onset:
            vel = vel + acc
        pos, vel = step(pos, vel)
        path.append(pos)
    return torch.stack(path, 1), vel


@torch.no_grad()
def opening(pos, vel, goals):
    actions = torch.tensor(ACTIONS)
    past = history(pos, vel)
    first = decide(render(past), goals, FUTURE, 1.)
    path, vel = advance(pos, vel, actions[first["ids"]], 0., 0, 4)
    second = decide(render(path), goals, FUTURE - 4, 1.)
    return dict(past=past, path=path, velocity=vel, first=first, second=second)


@torch.no_grad()
def compare(start, goals, gravity, onset):
    actions = torch.tensor(ACTIONS)
    path, vel = advance(start["path"][:, -1], start["velocity"],
                        actions[start["second"]["ids"]], gravity, 4, onset)
    prefix = torch.cat((start["path"], path), 1)
    result = replan(render(prefix[:, 3:]), goals)
    for name in ("fixed", "adaptive"):
        plan = result[name]
        tail, _ = advance(path[:, -1], vel, actions[plan["ids"]], gravity, 8, onset)
        d = errors(tail[:, -1], goals)
        plan.update(xy=torch.cat((prefix, tail), 1), distance=d, hit=d <= TARGET_RADIUS)
    actual = result["fixed"]["xy"][:, -1]
    result.update(before=errors(result["fixed"]["forecast"][:, -1], actual),
                  after=errors(result["revised"][:, -1], actual), velocity=vel)
    return result


def reachable(result, goals, gravity, onset):
    """决策已经结束。事后试完末段全部动作，检查是否还有命中机会。"""
    m = len(ACTIONS)
    pos = result["fixed"]["xy"][:, 7]
    all_paths, _ = advance(pos.repeat_interleave(m, 0), result["velocity"].repeat_interleave(m, 0),
                           torch.tensor(ACTIONS).repeat(len(goals), 1), gravity, 8, onset)
    best = errors(all_paths[:, -1].reshape(-1, m, 2), goals[:, None]).amin(1)
    return best <= TARGET_RADIUS


def evaluate(seed=TEST_SEED):
    pos, vel, goals, _ = questions(N, seed)
    start = opening(pos, vel, goals)
    rows = []
    for gravity, onset in CONDITIONS:
        r = compare(start, goals, gravity, onset)
        a, b = r["fixed"], r["adaptive"]
        available = reachable(r, goals, gravity, onset)
        rows.append(dict(gravity=gravity, onset=onset, n=len(goals),
                         estimate=r["estimates"].mean(0).tolist(),
                         mae=(r["estimates"] - gravity).abs().mean(0).tolist(),
                         before=r["before"].mean().item(), after=r["after"].mean().item(),
                         fixed=int(a["hit"].sum()), adaptive=int(b["hit"].sum()),
                         changed=int((a["ids"] != b["ids"]).sum()),
                         rescued=int((b["hit"] & ~a["hit"]).sum()),
                         lost=int((~b["hit"] & a["hit"]).sum()), reachable=int(available.sum()),
                         fixedDistance=a["distance"].mean().item(),
                         adaptiveDistance=b["distance"].mean().item()))
    return rows


def run_scene(scene, goal, gravity, onset):
    pos, vel, goals, _ = questions(N, TEST_SEED)
    i = scene - 1
    target = goals[i:i+1] if goal is None else torch.tensor([goal], dtype=torch.float32)
    start = opening(pos[i:i+1], vel[i:i+1], target)
    r = compare(start, target, gravity, onset)

    def plan(p):
        idx = p["ids"].item()
        return dict(id=idx, dv=ACTIONS[idx], forecast=numbers(p["forecast"][0]))

    case = dict(scene=scene, goal=numbers(target[0]), gravity=gravity, onset=onset,
                past=numbers(start["past"][0]), common=[plan(start[k]) for k in ("first", "second")],
                y=numbers(r["y"][0]), estimates=numbers(r["estimates"][0]),
                revised=numbers(r["revised"][0]), before=r["before"].item(),
                after=r["after"].item(), reachable=reachable(r, target, gravity, onset).item())
    for key in ("fixed", "adaptive"):
        p = r[key]
        case[key] = dict(**plan(p), xy=numbers(p["xy"][0]), hit=p["hit"].item(),
                         distance=p["distance"].item())
    return case


if __name__ == "__main__":
    presets = [(500, .2, 4), (500, 0., 4), (500, .2, 6),
               (500, .2, 8), (500, .3, 4), (69, 0., 4)]
    data = dict(cases=[run_scene(i, None, g, t) for i, g, t in presets],
                rows=evaluate(), radius=TARGET_RADIUS)
    (RUNS / "lesson9.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    for row in data["rows"]:
        print(row["gravity"], row["onset"], row["fixed"], row["adaptive"], row["reachable"])
