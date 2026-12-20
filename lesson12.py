"""第十二课。用动作条件 JEPA 设计实验，在有限次数内辨认隐藏的物理环境。"""

from copy import deepcopy
from functools import lru_cache
import json

import torch
from torch.nn import functional as F

from experiment import RUNS, numbers
from lesson3 import generator
from lesson4 import decode
from lesson5 import history, imagine, openings, predict, predictor
from lesson5_world import ACTIONS
from lesson6 import load_model
from lesson10 import rollout, worlds
from physics import FUTURE, SIZE, render

RULES, _ = worlds(73)
WEIGHTS = RUNS / "lesson12.pt"
STEPS, BATCH = 1200, 96
GRID, NOISE = 4, 1.25
LIMIT, CONFIDENCE = 5, .90


def execute(pos, speed, push, rule):
    """4 帧准备画面结束后，推一次，隐藏规律从此刻开始作用。"""
    xy, _ = rollout(pos, speed + push, **rule)
    return xy[:, 1:FUTURE + 1]


@torch.no_grad()
def read_ball(encoder, probe, endpoint):
    return decode(encoder.encode(render(endpoint)), probe)


def train_members():
    """按已知实验台分组学习。考试时只加载预测器和独立校准的误差尺度。"""
    encoder, first, probe = load_model()
    actions = torch.tensor(ACTIONS)
    params, scales = [], []
    for i, (name, rule) in enumerate(RULES.items()):
        net = deepcopy(first)
        if i:
            rng = generator(12000 + i)
            net.train()
            opt = torch.optim.AdamW(net.parameters(), lr=.0012)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00012)
            for _ in range(STEPS):
                pos, speed = openings(BATCH, rng)
                push = actions[torch.randint(len(actions), (BATCH,), generator=rng)]
                with torch.no_grad():
                    features = encoder.encode(render(history(pos, speed)))
                    target = encoder.encode(render(execute(pos, speed, push, rule)))
                loss = F.mse_loss(predict(net, features, push), target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
            params.append(net.state_dict())
        # 校准用另一组开场，估计预测终点与视觉读数之间的逐轴均方根误差。
        with torch.no_grad():
            rng = generator(12100 + i)
            pos, speed = openings(1024, rng)
            push = actions[torch.randint(len(actions), (len(pos),), generator=rng)]
            z = encoder.encode(render(history(pos, speed)))
            predicted = decode(predict(net.eval(), z, push)[:, -1], probe)
            actual = read_ball(encoder, probe, execute(pos, speed, push, rule)[:, -1])
            rms = (predicted - actual).square().mean(0).sqrt()
            scales.append(rms)
            print(name, "calibration RMS", numbers(rms), flush=True)
    torch.save(dict(members=params, rms=torch.stack(scales), names=list(RULES)), WEIGHTS)
    models.cache_clear()


@lru_cache(maxsize=1)
def models():
    encoder, first, probe = load_model()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if state["names"] != list(RULES):
        raise ValueError("请重新训练第十二课的预测器")
    nets = [first]
    for params in state["members"]:
        net = predictor()
        net.load_state_dict(params)
        nets.append(net.eval())
    return encoder, nets, probe, (state["rms"].square() + NOISE**2).sqrt()


def entropy(p):
    """沿最后一维计算熵，单位 bit。"""
    return -(p * p.clamp_min(1e-30).log2()).sum(-1)


def likelihood(ends, sigma):
    """预测落点 [开场, 动作, 世界, xy] → 每个相机格的概率，边格接收越界读数。"""
    edges = torch.arange(1, GRID) * (SIZE / GRID)
    cdf = torch.special.ndtr((edges - ends.double().unsqueeze(-1)) / sigma.unsqueeze(-1))
    axis = F.pad(cdf, (0, 1), value=1) - F.pad(cdf, (1, 0))
    x, y = axis.unbind(-2)
    cells = (y.unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2).clamp_min(1e-12)
    return cells / cells.sum(-1, keepdim=True)


def information(prior, probs):
    """I(环境; 落格 | 动作) = 混合分布熵 − 各环境内部的加权平均熵。"""
    mix = (prior[:, None, :, None] * probs).sum(2)
    return (entropy(mix) - (prior[:, None] * entropy(probs)).sum(2)).clamp_min(0)


def posterior(prior, chosen, cell):
    """实际落格一旦揭晓，只用选中动作下该格的概率更新。"""
    evidence = chosen[torch.arange(len(cell)), :, cell]
    weights = prior * evidence
    return weights / weights.sum(1, keepdim=True)


def choose(strategy, gains, random_ids):
    if strategy in ("active", "uniform"):
        return gains.argmax(1)
    if strategy == "passive":
        return torch.zeros_like(random_ids)
    if strategy == "strong":
        return len(ACTIONS) - 16 + (random_ids - 1) % 16
    if strategy == "random":
        return random_ids
    raise ValueError("未知探索方式")


def observe(encoder, probe, pos, speed, push, hidden, noise):
    """只执行已选动作。相机读取实际末帧的视觉特征，加测量噪声后只报告一个格号。"""
    xy = torch.empty(len(pos), FUTURE, 2)
    for i, rule in enumerate(RULES.values()):
        mask = hidden == i
        if mask.any():
            xy[mask] = execute(pos[mask], speed[mask], push[mask], rule)
    reading = read_ball(encoder, probe, xy[:, -1]) + noise
    x, y = (reading / (SIZE / GRID)).floor().long().clamp(0, GRID - 1).unbind(1)
    return y * GRID + x, xy


STRATEGIES = ("active", "uniform", "random", "strong", "passive")
OPENINGS = 100


def summarize(prior, counts, hidden):
    confidence, guess = prior.max(1)
    stopped = confidence >= CONFIDENCE
    correct = stopped & (guess == hidden)
    return dict(total=len(counts), solved=int(correct.sum()),
                wrong=int((stopped & ~correct).sum()), unsure=int((~stopped).sum()),
                trials=int(counts.sum()),
                curve=[int((correct & (counts <= i)).sum()) for i in range(1, LIMIT + 1)],
                byWorld=[int((correct & (hidden == i)).sum()) for i in range(len(RULES))])


@torch.no_grad()
def run_experiment(seed):
    encoder, nets, probe, sigma = models()
    torch.set_num_threads(2)
    actions = torch.tensor(ACTIONS)
    # 一道题的隐藏规律不变。下一次实验换一个可见的发球开场。
    # 每个开场分别在五种环境出题，同题各策略共享相同开场序列与噪声。
    n = len(nets)
    hidden = torch.arange(n).repeat(OPENINGS)
    total = len(hidden)
    starts = generator(8000000 + seed)
    camera = generator(9000000 + seed)
    random_push = generator(10000000 + seed)
    prior = {k: torch.full((total, n), 1 / n, dtype=torch.float64) for k in STRATEGIES}
    counts = {k: torch.zeros(total, dtype=torch.long) for k in STRATEGIES}
    powers = torch.zeros(5, dtype=torch.long)
    cases = [{k: [] for k in STRATEGIES} for _ in range(n)]
    forecasts = []
    for _ in range(LIMIT):
        pos, speed = openings(OPENINGS, starts)
        past = history(pos, speed)
        features = encoder.encode(render(past))
        paths = torch.stack([imagine(net, features, actions, probe) for net in nets], dim=2)
        # 展示题共用相同开场。这里只保存网络的试算，不执行备选动作。
        forecasts.append(paths[0].double().numpy().round(4).tolist())
        probs = likelihood(paths[..., -1, :], sigma)
        # 消融对照只按开场设计，每次选动作都假设五个世界等可能，停止仍用累积证据。
        uniform = information(probs.new_full((OPENINGS, n), 1 / n), probs)
        noise = NOISE * torch.randn(total, 2, generator=camera)
        random_ids = torch.randint(1, len(actions), (total,), generator=random_push)
        for key in STRATEGIES:
            live = (prior[key].amax(1) < CONFIDENCE).nonzero().flatten()
            if not len(live):
                continue
            opening = live // n
            before = prior[key][live]
            options = probs[opening]
            gains = information(before, options) if key == "active" else uniform[opening]
            ids = choose(key, gains, random_ids[live])
            if key == "active":
                powers += torch.bincount((ids + 15) // 16, minlength=5)
            chosen = options[torch.arange(len(ids)), ids]
            # 动作到此已经锁定，只有物理执行端可以读出隐藏环境。
            cell, xy = observe(encoder, probe, pos[opening], speed[opening],
                               actions[ids], hidden[live], noise[live])
            after = posterior(before, chosen, cell)
            prior[key][live] = after
            counts[key][live] += 1
            # 固定展示第一个开场的五道题。真实路径仅供回放，不送进选择器。
            for j in (live < n).nonzero().flatten().tolist():
                action = int(ids[j])
                current = information(before[j:j+1], options[j:j+1])[0]
                cases[int(live[j])][key].append(dict(
                    action=action, gains=numbers(current), cell=int(cell[j]),
                    before=numbers(before[j]), after=numbers(after[j]),
                    evidence=numbers(chosen[j, :, cell[j]]),
                    past=numbers(past[0]), xy=numbers(xy[j]),
                    drop=float(entropy(before[j]) - entropy(after[j])),
                    stopped=bool(after[j].max() >= CONFIDENCE)))
    stats = {k: summarize(prior[k], counts[k], hidden) for k in STRATEGIES}
    return dict(seed=seed, grid=GRID, noise=NOISE, sigma=numbers(sigma),
                limit=LIMIT, threshold=CONFIDENCE, actions=ACTIONS, worlds=list(RULES),
                cases=cases, forecasts=forecasts, stats=stats, powers=powers.tolist())


if __name__ == "__main__":
    data = run_experiment(73)
    (RUNS / "lesson12.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
