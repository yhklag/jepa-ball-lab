"""第二十二课。对冻结 GRU 的记忆做一次编辑，再用原网络独立推演四帧。"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS, numbers
from lesson20 import camera
from lesson21 import WEIGHTS as PRIOR, WIDTH, blank, frozen_encoder, frozen_gru, schedule
from lesson21_world import DIRECTIONS, LEVELS, grid, openings
from lesson22_world import HORIZON, LABELS, physical, trials
from physics import SIZE

METHODS = ["保留原记忆", "平均平移", "条件编辑", "只保留约束", "双重约束", "重放目标指令"]
WEIGHTS = RUNS / "lesson22.pt"
FIELDS = (8, 3, 5)
# 0～15 给出一个新属性，16～135 给出一条完整的植入指令。
REQUESTS = torch.cat([torch.eye(sum(FIELDS)), torch.cat([
    F.one_hot(column - 1, size).float() for column, size in zip(LABELS[1:].T, FIELDS)
], 1)])


def request(task, target):
    if task == 4:
        return target + 15
    field = min(task, 2)
    return sum(FIELDS[:field]) + LABELS[target, field] - 1


def editor():
    return nn.Sequential(nn.Linear(WIDTH + sum(FIELDS), 192), nn.SiLU(), nn.Linear(192, 192),
                         nn.SiLU(), nn.Linear(192, WIDTH))


def edit(model, h, query):
    # 普通编辑只收到一个新属性，另外两个属性的输入位全部为零。
    return (h + model(torch.cat([h, query], -1))).clamp(-1, 1)


def reader():
    return nn.Sequential(nn.Linear(WIDTH, 160), nn.SiLU(), nn.Linear(160, 19))


def decode(probe, h):
    return torch.stack([part.argmax(-1) for part in probe(h).split((9, 4, 6), -1)], -1)


def load_grus(device):
    varied = torch.load(PRIOR, map_location="cpu", weights_only=True)["varied"]
    return [frozen_gru(weights).to(device) for weights in (None, varied)]


@torch.no_grad()
def bank(net, base):
    """枚举第 30 帧的自然记忆，包括无发令条件。第 31 帧留在干预之后。"""
    neutral = net.body(base[:, :-1])[1][0]
    ix = grid(len(base), (1, 2, 3, 4, 5))
    h = torch.cat([net.body(schedule(base, col)[:, :-1])[1][0] for col in ix.split(2048, 1)])
    return torch.cat([neutral[:, None], h.view(len(base), -1, WIDTH)], 1)


def conditions(models, means, source, command, reference):
    moved = (source + means[command]).clamp(-1, 1)
    query = REQUESTS.to(source.device)[command]
    learned = [edit(model, source, query) for model in models]
    # 目标重放是一条独立的参照分支，不提供给编辑器。
    return torch.stack([source, moved, *learned, reference])


def rollout(net, encoder, memory, last, center):
    """先接收第 31 帧的共同观察，往后只看自己的预测，期间没有新动作。"""
    state = memory.unsqueeze(0).contiguous()
    x = last
    path = []
    for t in range(HORIZON):
        _, state = net.body(x[:, None], state)
        if t == 0:
            read_at = state[0]
        pos = center + x[:, -4:-2] + net.head(state[0])[:, -2:]
        path.append(pos)
        if t < HORIZON - 1:
            # 保留越界预测的原始误差。只把下一轮相机的输入限制到画布上。
            z, seen = camera(encoder, pos.clamp(0, SIZE))
            x = torch.cat([z, seen / 8 - 2, seen - center, torch.zeros_like(pos)], -1)
            center = seen
    return read_at, torch.stack(path, 1)


def predict(net, encoder, probe, states, last, centers):
    m, n, _ = states.shape
    h, paths = rollout(net, encoder, states.flatten(0, 1), last.repeat(m, 1), centers.repeat(m, 1))
    return decode(probe, h).view(m, n, 3), paths.view(m, n, HORIZON, 2)


def describe(label):
    d, p, age = label.tolist()
    return [("无", *DIRECTIONS)[d], (0., *LEVELS)[p], age]


@torch.no_grad()
def replay(seed, report, saved):
    encoder = frozen_encoder()[0]
    opening = openings(1, seed)
    base, center = blank(encoder, opening, "cpu")
    groups = []
    for net, params, group in zip(load_grus("cpu"), saved, report["groups"], strict=True):
        models, probe = [editor().eval() for _ in params["editors"]], reader().eval()
        for model, weights in zip(models, params["editors"], strict=True):
            model.load_state_dict(weights)
        probe.load_state_dict(params["reader"])
        memories = bank(net, base)[0]
        examples = []
        for task, arrays in enumerate(trials(1)):
            row = (seed % 8) * 3 + seed % 3
            b, src, dst = (column[row:row + 1] for column in arrays)
            states = conditions(models, params["means"], memories[src], request(task, dst), memories[dst])
            read, paths = predict(net, encoder, probe, states, base[:, -1], center)
            modes = [dict(read=describe(read[i, 0]), path=numbers(paths[i, 0]),
                          delta=numbers(states[i, 0] - states[0, 0])) for i in range(len(METHODS))]
            examples.append(dict(source=describe(LABELS[src[0]]), target=describe(LABELS[dst[0]]),
                                 start=numbers(opening[0][0, -1]), factual=numbers(physical(opening, b, src)[0]),
                                 counter=numbers(physical(opening, b, dst)[0]), states=modes))
        groups.append(dict(group, examples=examples))
    return dict(report, seed=seed, groups=groups)


def run_experiment(seed):
    torch.set_num_threads(2)
    saved = json.loads((RUNS / "lesson22.json").read_text("utf8"))
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    return replay(seed, saved, weights)
