"""第二十三课。只读出第31帧的隐藏状态，编辑一次，再自由推演六步。"""
import json

import torch
from torch import nn

from experiment import RUNS, numbers
from lesson4 import frozen_encoder
from lesson20 import camera, tokens
from lesson21 import WIDTH, frozen_gru
from lesson21_world import DIRECTIONS, LEVELS
from lesson22 import edit
from lesson23_world import ACTIONS, AGES, ENVS, PAIRS, STATES, STEPS, openings, physical, records
from physics import SIZE, render

METHODS = ["保留原记忆", "仅确定环境", "混合环境", "分项约束", "再加轨迹约束", "重放目标指令"]
WEIGHTS = RUNS / "lesson23.pt"
FIELDS = (3, 3, 8, 3)


def request(src, dst):
    env, age = STATES[dst]
    source_env, source_age = STATES[src]
    if (source_env == env) == (source_age == age):
        raise ValueError("每次只能修改一项")
    return age if env == source_env else 3 + env


QUERIES = torch.eye(6)


def editor():
    return nn.Sequential(nn.Linear(WIDTH + 6, 192), nn.SiLU(), nn.Linear(192, 192),
                         nn.SiLU(), nn.Linear(192, WIDTH))


def reader():
    return nn.Sequential(nn.Linear(WIDTH, 192), nn.SiLU(), nn.Linear(192, sum(FIELDS)))


def decode(probe, h):
    return torch.stack([p.argmax(-1) for p in probe(h).split(FIELDS, -1)], -1)


def labels(actions):
    return torch.stack([torch.cat([torch.tensor(pair).expand(len(actions), -1), ACTIONS[actions]], -1)
                        for pair in STATES])


@torch.no_grad()
def bank(net, encoder, opening, rows, actions, device):
    # 各环境共用同一影片。所有输入到第31帧截止，包含这一帧已经发出的动作。
    z, pos = camera(encoder, opening[0].to(device))
    states = []
    for state in range(len(STATES)):
        cmd = records(opening, state, rows, actions).to(device)
        x = tokens(z[rows], pos[rows], cmd)
        states.append(torch.cat([net.body(chunk)[1][0] for chunk in x.split(1024)]))
    seen = pos[rows, -1]
    return torch.stack(states), torch.cat([seen, seen - pos[rows, -2]], -1)


def change(model, h, src, dst):
    query = QUERIES[request(src, dst)].to(h.device).expand(len(h), -1)
    return edit(model, h, query)


def conditions(models, h, src, dst):
    edited = [change(model, h[src], src, dst) for model in models]
    return torch.stack([h[src], *edited, h[dst]])


def rollout(net, encoder, h, motion):
    """第31帧已处理。只回送自己的预测画面，保留从位置到像素的梯度。"""
    center, move = motion.chunk(2, -1)
    grid = torch.arange(SIZE, device=h.device) + .5
    path = []
    for step in range(STEPS):
        pred = center + move + net.head(h)[:, -2:]
        path.append(pred)
        if step == STEPS - 1:
            break
        image = render(pred.clamp(0, SIZE))
        z = encoder.encode(image)
        xy = torch.stack([image.sum(-2) @ grid, image.sum(-1) @ grid], -1)
        seen = xy / image.sum((-2, -1))[:, None]
        move = seen - center
        center = seen
        x = torch.cat([z, seen / 8 - 2, move, torch.zeros_like(move)], -1)
        _, state = net.body(x[:, None], h[None].contiguous())
        h = state[0]
    return torch.stack(path, 1)


def predict(net, encoder, probe, states, motion):
    m, n, _ = states.shape
    paths = rollout(net, encoder, states.flatten(0, 1), motion.repeat(m, 1))
    return decode(probe, states), paths.view(m, n, STEPS, 2)


def describe(values):
    env, age, direction, level = values.tolist()
    return [ENVS[env], AGES[age], DIRECTIONS[direction], LEVELS[level]]


def restore(saved, device):
    models, probe = [editor() for _ in saved["editors"]], reader()
    for model, params in zip(models, saved["editors"], strict=True):
        model.load_state_dict(params)
        model.eval().to(device)
    probe.load_state_dict(saved["probe"])
    return models, probe.eval().to(device)


@torch.no_grad()
def replay(seed, report, saved):
    models, probe = restore(saved, "cpu")
    net, encoder = frozen_gru(), frozen_encoder()[0]
    opening = openings(1, seed)
    rows, actions = torch.tensor([0]), torch.tensor([seed % len(ACTIONS)])
    h, motion = bank(net, encoder, opening, rows, actions, "cpu")
    target = labels(actions)
    examples = []

    def branches(state):
        count = 2 if STATES[state][0] == 2 else 1
        return numbers(physical(opening, state, rows, actions)[0, :count])

    for src, dst in PAIRS:
        states = conditions(models, h, src, dst)
        read, path = predict(net, encoder, probe, states, motion)
        examples.append(dict(source=describe(target[src, 0]), target=describe(target[dst, 0]),
                             history=opening[2][0, STATES[src][0]].tolist(),
                             altHistory=opening[2][0, STATES[dst][0]].tolist(),
                             start=numbers(opening[0][0, -1]), factual=branches(src), counter=branches(dst),
                             states=[dict(read=describe(r[0]), path=numbers(p[0]))
                                     for r, p in zip(read, path, strict=True)]))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    torch.set_num_threads(2)
    report = json.loads((RUNS / "lesson23.json").read_text("utf8"))
    return replay(seed, report, torch.load(WEIGHTS, map_location="cpu", weights_only=True))
