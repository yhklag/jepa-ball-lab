"""第十课。只给预测器看图像流，在线更新，分开测新知识和旧记忆。"""

from copy import deepcopy
import json
import math
import random

import torch
from torch.nn import functional as F

from experiment import RUNS, TEST_SIZE, errors, numbers
from lesson3 import generator
from lesson4 import decode, frozen_encoder
from model import DIM
from physics import CONTEXT, FUTURE, RADIUS, SIZE, render

BATCH, MEMORY, STEPS = 32, 512, 64
LR = .0006


def worlds(seed):
    """环境掌握参数，学习器看不到参数、切换时刻、碰撞标记或世界编号。"""
    rng = random.Random(seed)
    angle = rng.uniform(0, 2 * math.pi)
    a = rng.uniform(.09, .16)
    force = (a * math.cos(angle), a * math.sin(angle))
    drag = rng.uniform(.08, .16)
    restitution = rng.uniform(.25, .55)
    rules = dict(old={}, force=dict(force=force), drag=dict(drag=drag),
                 wall=dict(restitution=restitution),
                 mixed=dict(force=force, drag=drag, restitution=restitution))
    order = ["force", "drag", "wall"]
    rng.shuffle(order)
    return rules, order + ["mixed", "old"]


def initial(n, rng):
    # 跟第一课相同的初始位置和速度分布。
    u = torch.rand(n, 4, generator=rng)
    start = RADIUS + u[:, :2] * (SIZE - 2 * RADIUS)
    angle = u[:, 2] * (2 * math.pi)
    velocity = (.75 + 1.25 * u[:, 3:]) * torch.stack((angle.cos(), angle.sin()), 1)
    return start, velocity


def rollout(start, velocity, force=(0., 0.), drag=0., restitution=1.):
    """按帧积分。每轴每帧至多撞一次，碰撞后剩余时间按反弹速度走。"""
    x, v = start, velocity
    a = x.new_tensor(force)
    path = [x]
    hits = torch.zeros(len(start), dtype=torch.bool)
    for t in range(1, CONTEXT + FUTURE):
        v = (1 - drag) * v + a
        x = x + v
        contact = ((x <= RADIUS) & (v < 0)) | ((x >= SIZE - RADIUS) & (v > 0))
        wall = x.clamp(RADIUS, SIZE - RADIUS)
        x = wall - restitution * (x - wall)
        v = torch.where(contact, -restitution * v, v)
        if t >= CONTEXT:
            hits |= contact.any(1)
        path.append(x)
    return torch.stack(path, 1), hits


def learner(encoder):
    # 每组从相同权重开始。切换环境时不重置网络或 Adam 的动量。
    net = deepcopy(encoder.predictor).requires_grad_(True).train()
    return net, torch.optim.Adam(net.parameters(), lr=LR)


def predict(net, history):
    return net(history.flatten(1)).reshape(-1, FUTURE, DIM)


def learn_batch(encoder, learners, frames, memory, rng):
    """先各自预测，再揭晓未来画面。复习组只额外读取独立的旧片段特征。"""
    history = encoder.encode(frames[:, :CONTEXT])
    guesses = {k: predict(net, history) for k, (net, _) in learners.items()}
    target = encoder.encode(frames[:, CONTEXT:])
    losses = {}
    for k, (net, optimizer) in learners.items():
        loss = F.mse_loss(guesses[k], target)
        losses[k] = loss.item()  # 当前新片段，更新前，两组记录口径一致
        if k == "replay":
            old = memory[torch.randint(len(memory), (len(frames),), generator=rng)]
            review = F.mse_loss(predict(net, old[:, :CONTEXT]), old[:, CONTEXT:])
            loss = .5 * (loss + review)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return losses


@torch.no_grad()
def examine(net, probe, exams, indices):
    """独立考卷只读。固定探针把预测特征译回球心，仅供评分和画图。"""
    result = {}
    for name, (history, xy, hits) in exams.items():
        forecast = decode(predict(net, history), probe)
        end = errors(forecast[:, -1], xy[:, -1])
        result[name] = dict(error=end.mean().item(),
                            hitError=end[hits].mean().item() if hits.any() else None,
                            paths=numbers(forecast[indices]))
    return result


def run_experiment(seed):
    torch.set_num_threads(2)
    encoder, probe = frozen_encoder()
    rules, order = worlds(seed)
    # 考试、旧记忆、在线数据和抽样各用一条独立随机流。
    start, velocity = initial(TEST_SIZE, generator(1000000 + seed))
    exams, scenes = {}, {}
    for name, rule in rules.items():
        xy, hits = rollout(start, velocity, **rule)
        exams[name] = encoder.encode(render(xy[:, :CONTEXT])), xy, hits
    # 展示时优先选路径较长、起点远离边缘的反弹球，再选直线球。与预测无关。
    old_hits = exams["old"][2]
    clear = (velocity.norm(dim=1) > 1.6) & ((start - SIZE / 2).abs().amax(1) < 9)
    indices = [int(mask.nonzero()[0]) for mask in (old_hits & clear, ~old_hits) if mask.any()]
    indices = list(dict.fromkeys(indices + list(range(min(4, TEST_SIZE)))))[:4]
    for name, (_, xy, hits) in exams.items():
        scenes[name] = dict(xy=numbers(xy[indices]), hits=int(hits.sum()))

    prior, _ = rollout(*initial(MEMORY, generator(2000000 + seed)))
    memory = encoder.encode(render(prior))
    stream, review = generator(3000000 + seed), generator(4000000 + seed)
    learners = {k: learner(encoder) for k in ("plain", "replay")}
    baseline = examine(encoder.predictor, probe, exams, indices)
    origin = torch.nn.utils.parameters_to_vector(encoder.predictor.parameters())
    history = [dict(step=0, world="old", plain=baseline, replay=baseline,
                    shift=dict(plain=0., replay=0.))]
    losses = []
    for name in order:
        for i in range(1, STEPS + 1):
            xy, _ = rollout(*initial(BATCH, stream), **rules[name])
            losses.append(learn_batch(encoder, learners, render(xy), memory, review))
            if i in (8, STEPS):
                snap = dict(step=len(losses), world=name, shift={})
                for k, (net, _) in learners.items():
                    snap[k] = examine(net, probe, exams, indices)
                    weights = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
                    snap["shift"][k] = ((weights - origin).norm() / origin.norm()).item()
                history.append(snap)
    return dict(seed=seed, rules=rules, order=order, scenes=scenes, history=history,
                batch=BATCH, memory=MEMORY, steps=STEPS, count=TEST_SIZE,
                lr=LR, losses=losses)


if __name__ == "__main__":
    data = run_experiment(73)
    (RUNS / "lesson10.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
