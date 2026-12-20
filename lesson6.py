"""第六课。固定第五课的视觉模型，对同一开场做一次规划与反馈纠偏。"""

import json
import math
from functools import lru_cache

import torch

from experiment import RUNS, errors, numbers
from lesson3 import generator
from lesson5 import choose, history, imagine, make_exam, predictor
from lesson5_world import ACTIONS, SCENES, TARGET_RADIUS
from model import BallJEPA
from physics import CONTEXT, FUTURE, RADIUS, SIZE, render

INTERVAL = 4


@lru_cache(maxsize=1)
def load_model():
    torch.set_num_threads(4)
    state = torch.load(RUNS / "lesson5.pt", map_location="cpu", weights_only=True)
    encoder = BallJEPA()
    encoder.encoder.load_state_dict(state["encoder"])
    net = predictor()
    net.load_state_dict(state["predictor"])
    return encoder.eval(), net.eval(), state["probe"]


def decide(images, goals, remaining):
    """控制器只接收当前 4 帧灰度图、目标和剩余帧数。"""
    encoder, net, probe = load_model()
    actions = torch.tensor(ACTIONS)
    candidates = imagine(net, encoder.encode(images), actions, probe)[:, :, :remaining]
    ids = choose(candidates, goals)
    coast = errors(candidates[:, 0, -1], goals)
    return ids, candidates[torch.arange(len(ids)), ids], coast


def step(pos, velocity):
    p = pos + velocity
    left, right = p < RADIUS, p > SIZE - RADIUS
    p = torch.where(left, 2 * RADIUS - p, p)
    p = torch.where(right, 2 * (SIZE - RADIUS) - p, p)
    return p, torch.where(left | right, -velocity, velocity)


def roll(position, velocity, goals, first, when, impulse, *, replay=None):
    """replay 为预定的后两步动作编号时，跳过现场观测。"""
    actions = torch.tensor(ACTIONS)
    x, v = position, velocity + actions[first[0]]
    plans = [first]
    path = []
    for t in range(FUTURE):
        # +1 后施加的外力从 +2 才会改变画面。外力参数不传给 decide。
        if t == when:
            v = v + impulse
        if t and t % INTERVAL == 0:
            if replay is None:
                images = render(torch.stack(path[-CONTEXT:], dim=1))
                decision = decide(images, goals, FUTURE - t)
                plans.append(decision)
                ids = decision[0]
            else:
                ids = replay[t // INTERVAL - 1]
            v = v + actions[ids]
        x, v = step(x, v)
        path.append(x)
    return torch.stack(path, dim=1), plans


def compare(position, velocity, goals, winds):
    first = decide(render(history(position, velocity)), goals, FUTURE)
    clean, plans = roll(position, velocity, goals, first, None, None)
    script = [ids for ids, _, _ in plans[1:]]
    zeros = [torch.zeros_like(first[0])] * len(script)
    for when, impulse in winds:
        single, _ = roll(position, velocity, goals, first, when, impulse, replay=zeros)
        if when is None:
            fixed = mpc = clean
            decisions = plans
        else:
            fixed, _ = roll(position, velocity, goals, first, when, impulse, replay=script)
            mpc, decisions = roll(position, velocity, goals, first, when, impulse)
        yield dict(single=single, script=fixed, mpc=mpc), decisions, script


@torch.no_grad()
def run_scene(scene, goal, when, direction, strength):
    start, speed, _ = SCENES[scene]
    pos, vel, target = torch.tensor([start]), torch.tensor([speed]), torch.tensor([goal])
    angle = direction * math.pi / 4
    wind = strength * torch.tensor([[math.cos(angle), math.sin(angle)]])
    paths, decisions, script = next(compare(pos, vel, target, [(when, wind)]))
    plans = [dict(t=i * INTERVAL, id=int(ids[0]), dv=ACTIONS[int(ids[0])],
                  forecast=numbers(forecast[0]), coast=coast.item())
             for i, (ids, forecast, coast) in enumerate(decisions)]
    case = dict(scene=scene, goal=goal, when=when, direction=direction, strength=strength,
                wind=numbers(wind[0]), past=numbers(history(pos, vel)[0]), plans=plans,
                script_ids=[plans[0]["id"]] + [int(ids[0]) for ids in script])
    for key, path in paths.items():
        d = errors(path[:, -1], target).item()
        case[key] = dict(xy=numbers(path[0]), distance=d, hit=d <= TARGET_RADIUS)
    return case


@torch.no_grad()
def evaluate():
    """同一批第五课试题。每题的干扰方向在三个时刻之间保持一致。"""
    exam = make_exam()
    goals = exam["goals"]
    angle = 2 * math.pi * torch.rand(len(goals), 1, generator=generator(61001))
    wind = torch.cat((angle.cos(), angle.sin()), 1)
    winds = [(None, None)] + [(t, wind) for t in (1, 5, 9)]
    trials = compare(exam["position"], exam["velocity"], goals, winds)
    rows = []
    for (when, _), (paths, decisions, _) in zip(winds, trials):
        row = dict(when=when, n=len(goals))
        hits = {}
        for key, path in paths.items():
            d = errors(path[:, -1], goals)
            hits[key] = d <= TARGET_RADIUS
            row[key] = dict(hits=int(hits[key].sum()), distance=d.mean().item())
        row["rescued"] = int((hits["mpc"] & ~hits["single"]).sum())
        row["lost"] = int((~hits["mpc"] & hits["single"]).sum())
        row["extra"] = sum(int((ids != 0).sum()) for ids, _, _ in decisions[1:]) / len(goals)
        rows.append(row)
    return rows


if __name__ == "__main__":
    presets = [(0, 1, 2, 1), (0, 5, 2, 1), (0, 9, 2, 1), (0, 1, 2, 0),
               (0, 1, 0, 1), (2, 1, 2, 1)]
    cases = [run_scene(i, SCENES[i][2], t, d, s) for i, t, d, s in presets]
    demo = dict(cases=cases, exam=evaluate(), radius=TARGET_RADIUS,
                goals=[scene[2] for scene in SCENES])
    (RUNS / "lesson6.json").write_text(json.dumps(demo, allow_nan=False), encoding="utf-8")
    for row in demo["exam"]:
        print(row)
