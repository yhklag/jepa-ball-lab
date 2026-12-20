"""第七课。把五个预测器的落点分歧用于闭环规划，分别检验预警和控制效果。"""

import json
import math
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from experiment import RUNS, errors, numbers
from lesson3 import generator
from lesson5 import history, imagine, openings, predictor, train
from lesson5_world import ACTIONS, SCENES, TARGET_RADIUS
from lesson6 import INTERVAL, load_model, step
from physics import CONTEXT, FUTURE, render

SEEDS = (173, 273, 373, 473)
WEIGHTS = RUNS / "lesson7.pt"


def train_members():
    """保留第五课的第一位成员，再按相同训练流程独立初始化、采样四次。"""
    members = []
    with TemporaryDirectory(dir=RUNS) as tmp:
        name = str(Path(tmp) / "member")
        for seed in SEEDS:
            run = train(lambda _: None, lambda: False, seed=seed, filename=name)
            state = torch.load(name + ".pt", map_location="cpu", weights_only=True)
            members.append(state["predictor"])
            print(f"seed={seed}  steps={state['step']}  seconds={run['seconds']}", flush=True)
    torch.save(dict(seeds=SEEDS, members=members), WEIGHTS)
    models.cache_clear()


@lru_cache(maxsize=1)
def models():
    encoder, first, probe = load_model()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    nets = [first]
    for params in state["members"]:
        net = predictor()
        net.load_state_dict(params)
        nets.append(net.eval())
    return encoder, nets, probe


def rank(ends, goals, risk):
    """ends 为 [开场, 动作, 成员, xy]。距离与分歧都用像素表示。"""
    center = ends.mean(2)
    gap = errors(center, goals[:, None])
    spread = ((ends - center[:, :, None]).square().sum(-1).mean(2)).sqrt()
    ids = (gap + risk * spread).argmin(1)
    return ids, gap, spread


def decide(images, goals, remaining, risk):
    encoder, nets, probe = models()
    features = encoder.encode(images)
    actions = torch.tensor(ACTIONS)
    paths = torch.stack([imagine(net, features, actions, probe)[:, :, :remaining]
                         for net in nets], dim=2)
    ends = paths[:, :, :, -1]
    ids, gap, spread = rank(ends, goals, risk)
    ix = torch.arange(len(ids)), ids
    return dict(ids=ids, gap=gap[ix], spread=spread[ix], ends=ends[ix],
                forecast=paths[ix].mean(1))


@torch.no_grad()
def play(position, velocity, goals, when, wind, risk):
    """两种控制器共用时钟、图像和候选动作。外力只作用于物理世界。"""
    x, v = position, velocity
    actions = torch.tensor(ACTIONS)
    path, plans = [], []
    for t in range(FUTURE):
        if t % INTERVAL == 0:
            past = torch.stack(path[-CONTEXT:], 1) if t else history(x, v)
            plan = decide(render(past), goals, FUTURE - t, risk)
            plans.append(plan)
            v = v + actions[plan["ids"]]
        if t == when:
            v = v + wind
        x, v = step(x, v)
        path.append(x)
    distance = errors(x, goals)
    last = plans[-1]
    return dict(path=torch.stack(path, dim=1), plans=plans, distance=distance,
                hit=distance <= TARGET_RADIUS, spread=last["spread"],
                error=errors(x, last["forecast"][:, -1]))


def run_scene(scene, goal, when, direction, strength, risk):
    pos, vel, _ = SCENES[scene]
    pos, vel = torch.tensor([pos]), torch.tensor([vel])
    theta = direction * torch.pi / 4
    wind = strength * torch.tensor([[math.cos(theta), math.sin(theta)]])
    case = dict(scene=scene, goal=goal, when=when, direction=direction, strength=strength,
                risk=risk, wind=numbers(wind[0]), past=numbers(history(pos, vel)[0]))
    for key, weight in (("bold", 0), ("safe", risk)):
        r = play(pos, vel, torch.tensor([goal]), when, wind, weight)
        plans = []
        for i, p in enumerate(r["plans"]):
            idx = p["ids"].item()
            plans.append(dict(t=i * INTERVAL, id=idx, dv=ACTIONS[idx], gap=p["gap"].item(),
                              spread=p["spread"].item(), ends=numbers(p["ends"][0]),
                              forecast=numbers(p["forecast"][0])))
        case[key] = dict(xy=numbers(r["path"][0]), distance=r["distance"].item(),
                         hit=r["hit"].item(), error=r["error"].item(), plans=plans)
    return case


def questions(n, seed):
    rng = generator(seed)
    pos, vel = openings(n, rng)
    goals = 4 + 24 * torch.rand(n, 2, generator=rng)
    angle = 2 * torch.pi * torch.rand(n, 1, generator=rng)
    wind = torch.cat((angle.cos(), angle.sin()), 1)
    return pos, vel, goals, wind


def metrics(r):
    d = r["distance"]
    return dict(hits=int(r["hit"].sum()), distance=d.mean().item(),
                tail=d.topk(math.ceil(len(d) / 10)).values.mean().item(),
                spread=r["spread"].mean().item(), error=r["error"].mean().item())


def bins(r, cuts):
    # 以 +8 的最后一次预测为准。其后没有其他主动动作改写目标轨迹。
    labels = torch.bucketize(r["spread"], cuts)
    groups = []
    for i in range(3):
        error = r["error"][labels == i]
        groups.append(dict(n=len(error), wrong=int((error > TARGET_RADIUS).sum()),
                           error=error.mean().item() if len(error) else None))
    return groups


def evaluate(n=512, seed=72002, weights=(1,)):
    x, v, g, wind = questions(512, 72001)
    calibration = play(x, v, g, 5, wind, 0)
    cuts = torch.quantile(calibration["spread"], torch.tensor([1/3, 2/3]))
    x, v, g, wind = questions(n, seed)
    rows = []
    for when in (None, 1, 5, 9):
        bold = play(x, v, g, when, wind, 0)
        for weight in weights:
            safe = play(x, v, g, when, wind, weight)
            rows.append(dict(when=when, risk=weight, bold=metrics(bold), safe=metrics(safe),
                             rescued=int((~bold["hit"] & safe["hit"]).sum()),
                             lost=int((bold["hit"] & ~safe["hit"]).sum()),
                             groups=bins(bold, cuts)))
    return dict(n=n, seed=seed, cuts=cuts.tolist(), calibration=bins(calibration, cuts), rows=rows)


def record():
    presets = [
        (0, [24, 9], 1, 0, 1),      # +4 时，追求更近和避开分歧导致相反的动作
        (2, [25, 4], 1, 0, 1),      # 激进命中
        (2, [20, 18], 9, 2, 1.4),   # 末次决策后突发外力
        (2, [20, 18], 9, 2, 0),     # 前一局的无干扰对照
        (0, [24, 9], 5, 2, 1),      # 两个策略一致
    ]
    cases = [run_scene(*args, risk=1) for args in presets]
    data = dict(cases=cases, exam=evaluate(), radius=TARGET_RADIUS,
                goals=[s[2] for s in SCENES])
    (RUNS / "lesson7.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    for row in data["exam"]["rows"]:
        print(row["when"], row["bold"]["hits"], row["safe"]["hits"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="重训并覆盖四个附加预测器")
    if parser.parse_args().train:
        train_members()
    record()
