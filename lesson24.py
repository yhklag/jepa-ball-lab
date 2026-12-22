"""第二十四课。由 JEPA 观测和 GRU 记忆预测三条轨迹，按试推证据更新概率。"""
import json
import math

import torch
from torch import nn

from experiment import RUNS, numbers
from lesson4 import frozen_encoder
from lesson20 import camera, tokens
from lesson21 import WIDTH, frozen_gru
from lesson21_world import DIRECTIONS, LEVELS, pushes
from lesson23_world import ACTIONS, STEPS, openings
from lesson24_world import (BUDGET, CELLS, EDGE, LAGS, SENSOR, SIGMA, THRESHOLD,
                            futures, observe, trials)

WEIGHTS = RUNS / "lesson24.pt"
METHODS = ("随机试推", "随机强推", "轨迹分歧", "信息增益", "直接看延迟")


@torch.no_grad()
def inputs(encoder, net, film):
    # 环境在第31帧才启用。共同热身影片中没有可供泄题的旧发令时间。
    z, seen = camera(encoder, film)
    commands = torch.zeros_like(seen)
    x = tokens(z, seen, commands)
    memory = net.body(x)[1][0]
    start, motion = seen[:, -1], seen[:, -1] - seen[:, -2]
    feature = torch.cat([memory, start / 8 - 2, motion], -1)
    force = pushes(*ACTIONS.T).to(film.device)
    return torch.cat([feature[:, None].expand(-1, len(force), -1),
                      force[None].expand(len(film), -1, -1)], -1), start


def predictor():
    # 每个分支同时输出六步相对位移，推理时无需调用物理模拟器。
    return nn.Sequential(nn.Linear(WIDTH + 6, 192), nn.SiLU(), nn.Linear(192, 192),
                         nn.SiLU(), nn.Linear(192, len(LAGS) * STEPS * 2),
                         nn.Unflatten(-1, (len(LAGS), STEPS, 2)))


def entropy(p):
    return -(p * p.clamp_min(1e-12).log2()).sum(-1)


def uncertainty(belief, rates):
    """下一推延迟的熵 = 关于环境的互信息 + 已知环境仍存在的条件熵。"""
    inherent = belief @ entropy(rates)
    knowledge = entropy(belief @ rates) - inherent
    return torch.stack([knowledge.clamp_min(0), inherent], -1)


def likelihood(delta, rates):
    """已知读数噪声。先算各轨迹第35帧落在九格的概率，再用环境混合。"""
    def cdf(bound):
        return .5 * (1 + torch.erf((bound - delta) / (SIGMA * math.sqrt(2))))

    low, high = cdf(-EDGE), cdf(EDGE)
    axis = torch.stack([low, high - low, 1 - high], -1)
    joint = (axis[..., 1, :, None] * axis[..., 0, None, :]).flatten(-2)
    mixed = (rates @ joint).clamp_min(1e-9)
    return mixed / mixed.sum(-1, keepdim=True)


def gains(belief, sensor):
    """环境熵的预期下降量。传感器自身的噪声不算收益。"""
    mix = (belief[:, None, :, None] * sensor).sum(2)
    return (entropy(mix) - (belief[:, None] * entropy(sensor)).sum(-1)).clamp_min(0)


def choose(method, belief, rates, delta, gain, random):
    if method == 0:
        return random
    if method == 1:
        return random // 3 * 3 + 2
    if method == 2:
        w = (belief @ rates)[:, None, :, None]
        center = (delta * w).sum(2, keepdim=True)
        return (w * (delta - center).square()).sum((2, 3)).argmax(-1)
    if method == 3:
        return gain.argmax(-1)
    raise ValueError("未知的试推策略")


def update(belief, likelihoods):
    p = belief * likelihoods
    return p / p.sum(-1, keepdim=True)


@torch.no_grad()
def explore(paths, start, rates, truth, draws, method, *, stop=True, trace=False):
    """前三个环境各 n 局。策略只看预测和信念，选完才从模拟器取得读数。"""
    _, lag, noise, random = draws
    device = paths.device
    row = torch.arange(len(lag), device=device)
    bg = row % len(paths)
    belief = paths.new_full((len(lag), 3), 1 / 3)
    count = torch.zeros_like(row)
    history = [belief]
    log = []
    delta = paths[bg, :, :, SENSOR] - start[bg, None, None]
    sensor = likelihood(delta, rates)
    for t in range(BUDGET):
        active = belief.max(-1).values < THRESHOLD if stop else torch.ones_like(row, dtype=torch.bool)
        count = count + active
        if method == 4:
            # 理想对照直接读到抽签结果，使用真实概率，不参加有噪声的策略排名。
            known = paths.new_tensor([[1., 0., 0.], [0., 0., 1.], [0., .5, .5]])
            evidence = known[:, lag[:, t]].T
        else:
            gain = gains(belief, sensor)
            action = choose(method, belief, rates, delta, gain, random[:, t])
            actual = truth[bg, action, lag[:, t]]
            cell = observe(actual[:, SENSOR] - start[bg], noise[:, t])
            evidence = sensor[row, action, :, cell]
            if trace:
                log.append((action, gain, actual, cell))
        belief = torch.where(active[:, None], update(belief, evidence), belief)
        history.append(belief)
    conf, index = belief.max(-1)
    decision = torch.where(conf >= THRESHOLD, index, -1)
    return count, decision, torch.stack(history), log


def example(paths, start, rates, truth, draws, method):
    count, decision, beliefs, log = explore(paths, start, rates, truth, draws, method, trace=True)
    results = []
    for env in range(3):
        records = []
        for t in range(int(count[env])):
            actions, gain, actual, cell = log[t]
            action = int(actions[env])
            d, level = ACTIONS[action].tolist()
            prior, post = beliefs[t:t + 2, env]
            prob = prior @ rates
            branch = paths[0, action]
            records.append(dict(action=[DIRECTIONS[d], LEVELS[level]],
                                gain=gain[env, action].item(), best=gain[env].max().item(),
                                prior=numbers(prior), post=numbers(post), prob=numbers(prob),
                                paths=numbers(branch), mean=numbers((branch * prob[:, None, None]).sum(0)),
                                actual=numbers(actual[env]), lag=LAGS[int(draws[1][env, t])],
                                obs=CELLS[int(cell[env])], before=numbers(uncertainty(prior, rates)),
                                after=numbers(uncertainty(post, rates))))
        results.append(dict(start=numbers(start[0]), steps=records, decision=int(decision[env])))
    return results


@torch.no_grad()
def replay(seed, report, weights):
    torch.set_num_threads(2)
    model = predictor().eval()
    model.load_state_dict(weights["model"])
    world = openings(1, seed)
    x, start = inputs(frozen_encoder()[0], frozen_gru(), world[0])
    paths = model(x) + start[:, None, None, None]
    truth, draws = futures(world), trials(1, seed, "cpu")
    runs = [example(paths, start, weights["rates"], truth, draws, m) for m in range(4)]
    return dict(report, seed=seed, examples=list(zip(*runs, strict=True)))


def run_experiment(seed):
    report = json.loads((RUNS / "lesson24.json").read_text("utf8"))
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    return replay(seed, report, weights)
