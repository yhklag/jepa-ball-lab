"""第二十六课。用重复观测检查预测器、环境和已有的未来分支。"""
import json

import torch

from experiment import RUNS
from lesson21_world import DIRECTIONS, LEVELS
from lesson23_world import ACTIONS
from lesson25 import (Branches, Tracker, WARMUP, WEIGHTS, frozen_encoder, frozen_gru,
                      inputs, predictor)
from lesson25_world import ROUNDS, SIGMA, STEPS, environment, simulate
from lesson3 import generator

SCENES = ("稳定对照", "观测噪声", "预测器偏差", "世界切换")
METHODS = ("保留原判断", "随机等力", "主动等力", "随机变力", "主动变力", "主动调度")
TIMES = (3, 5, 7, 9)
TRIALS = 32
WINDOW = 8
BUDGET = TRIALS * LEVELS[1]


class Inspector:
    """同一开场的前 3 帧都还没有受力。利用这段对照测量噪声和偏移。"""

    def __init__(self, n, device):
        self.buffer = torch.zeros(n, WARMUP, 3, 2, device=device)
        self.recent = torch.zeros(n, WINDOW, device=device)
        self.offset = torch.zeros(n, 2, device=device)
        self.cusum = torch.zeros(n, 2, device=device)
        self.watch = torch.zeros(n, device=device, dtype=torch.long)
        self.side = torch.zeros_like(self.watch)
        self.changed = self.watch.bool()
        self.prob = torch.full((n,), .5, device=device)
        self.t = 0

    def forecast(self, paths):
        mean = paths[:, 1] + self.prob[:, None, None] * (paths[:, 0] - paths[:, 1])
        return mean - self.offset[:, None]

    def observe(self, paths, seen):
        # 只接收动作对应的两个预测和摄像机读数，不读实际延迟、偏移或变化轮次。
        self.t += 1
        early = paths[:, 0, :3] - seen[:, :3]
        self.buffer = self.buffer.roll(-1, 1)
        self.buffer[:, -1] = early
        if self.t == WARMUP:
            self.anchor = self.buffer.mean((1, 2))
        window = self.buffer[:, -min(self.t, WINDOW):]
        scatter = window.var((1, 2), unbiased=False).mean(1).sqrt()
        delta = window.mean((1, 2)) - self.anchor if self.t > WARMUP else self.offset
        drift = delta.norm(dim=1)
        biased = drift > .66
        noisy = (scatter > .55) & ~biased
        self.offset = torch.where(biased[:, None], delta, 0.)
        # 保留全部推次，避免仅因某个延迟更难预测就把该类样本系统性丢掉。
        err = (paths - self.offset[:, None, None] - seen[:, None]).square().sum((2, 3))
        three = (err[:, 0] < err[:, 1]).float()
        self.recent = self.recent.roll(-1, 1)
        self.recent[:, -1] = three
        freq = self.recent[:, -min(self.t, WINDOW):].mean(1)
        alarm = torch.zeros_like(biased)
        label = torch.full_like(self.watch, -1)
        if self.t > WARMUP:
            # 第一段只提议方向。下一段 8 个新样本至少 6 个同向才改判。
            alt = self.cusum.new_tensor([.15, .85])
            ratio = 2 * torch.where(three.bool()[:, None], alt, 1 - alt)
            self.cusum = (self.cusum + ratio.log()).clamp_min(0)
            verify = self.watch == 1
            agree = torch.where(self.side.bool(), freq, 1 - freq)
            alarm = verify & (agree >= .75) & ~self.changed
            self.changed |= alarm
            score, side = self.cusum.max(1)
            propose = (self.watch == 0) & (score >= 7) & ~self.changed
            self.side = torch.where(propose, side, self.side)
            self.watch = torch.where(propose, WINDOW, (self.watch - 1).clamp_min(0))
            self.cusum[verify | propose] = 0
            updated = torch.where(alarm, (freq * WINDOW + 1) / (WINDOW + 2),
                                  .94 * self.prob + .06 * three)
            self.prob = torch.where(self.changed, updated, self.prob)
            label = torch.where(noisy, 1, 0)
            label = torch.where(biased, 2, label)
            label = torch.where(self.changed, 3, label)
        return dict(drift=drift, noise=scatter, freq=freq, alarm=alarm, label=label,
                    pending=self.watch > 0, post=self.prob)


def combine(history, groups, n):
    return {key: torch.stack([row[key] for row in history], 1).view(groups, n, len(history), *x.shape[1:])
            for key, x in history[0].items()}


@torch.no_grad()
def diagnose(enc, net, model, n, seed, device, demo=False):
    film, speed, forces, tape = environment(n, seed, device)
    _, draws, noise, random, first, _ = tape
    bank = Branches(model, *inputs(enc, net, film))
    s, bg = torch.cartesian_prod(torch.arange(len(SCENES), device=device),
                                torch.arange(n, device=device)).T
    # 上一课主动验证组产生动作，新诊断和旧报警器共用完整的观测记录。
    old = Tracker(bank, torch.full_like(bg, 5), bg)
    check = Inspector(len(bg), device)
    rng = generator(seed + 26000000)
    angle = torch.rand(n, generator=rng) * (2 * torch.pi)
    bias = 1.4 * torch.stack((angle.cos(), angle.sin()), 1).to(device)
    # 在原本抽到 5 的一半样本中，独立地将其中 80% 改为 3。
    flip = (torch.rand(n, ROUNDS, generator=rng) < .8).to(device)
    history = []
    for t in range(ROUNDS):
        _, action, _, _ = old.plan(random[bg, t])
        changed = t + 1 >= first[bg]
        sensor = (s == 1) & changed
        offset = bias[bg] * ((s == 2) & changed)[:, None]
        switch = (s == 3) & changed
        paths = bank.paths[bg, :, action][:, [3, 5]] + offset[:, None, None]
        prior = check.prob
        raw = paths.mean(1)
        fixed = check.forecast(paths)
        lag = torch.where(switch & flip[bg, t], 3, draws[0, bg, t])
        actual = simulate(film[bg, -1], speed[bg], forces[action], lag)
        seen = actual + noise[bg, t] * (1 + 2 * sensor[:, None, None])
        # 对旧算法，所有模板整体平移等价于对读数反向平移，轨迹间距保持不变。
        before = old.unexplained
        old_alarm = old.observe(action, seen - offset[:, None])[0]
        residual = (before + torch.where(old.evidence["best"] > 1.1, 3, -1)) >= 5
        row = check.observe(paths, seen)
        # 出题端在预测锁定后独立计算相同推力下的真实期望路径。
        truth = .5 + .4 * switch.float()
        targets = simulate(film[bg, -1, None], speed[bg, None], forces[action, None],
                           lag.new_tensor([3, 5]))
        mean = targets[:, 1] + truth[:, None, None] * (targets[:, 0] - targets[:, 1])
        row.update(old=old_alarm, residual=residual, rawError=(mean - raw).norm(dim=-1).mean(1),
                   fixedError=(mean - fixed).norm(dim=-1).mean(1))
        if demo:
            row.update(action=action, lag=lag, actual=actual, seen=seen, raw=raw, fixed=fixed,
                       prior=prior, truth=truth)
        history.append(row)
    return combine(history, len(SCENES), n), first, bank.start


class Examiner:
    """两条都可能出错的旧知识。逐条反证，撤销后仍在后台保留检验能力。"""

    def __init__(self, templates, mode, bg):
        self.mode, self.bg = mode, bg
        self.row = torch.arange(len(mode), device=mode.device)
        self.units = torch.zeros_like(mode)
        self.strong = torch.zeros_like(mode)
        self.previous = torch.full_like(mode, -1)
        self.paths = templates
        self.evidence = templates.new_zeros((len(mode), 2))
        self.retired = self.evidence.bool()
        self.count = templates.new_tensor([3., 3., 2., 2.]).repeat(len(mode), 1)
        self.t = 0
        # 每个可疑分支与最近的其他解释的距离。只用预测，不能看本轮抽签。
        gap = (templates[:, 2:, None] - templates[:, None]).square().sum(-1).mean(-1)
        gap[:, 0, 2] = torch.inf
        gap[:, 1, 3] = torch.inf
        self.gap = gap.amin(2).sqrt()

    def belief(self):
        count = self.count.clone()
        count[:, 2:].masked_fill_(self.retired, 0.)
        return count / count.sum(1, keepdim=True)

    def plan(self, random_dir, random_level):
        prior = self.belief()
        # 以 0.675 为一单位记账。等力组每轮 2，变力组 16 次 1、16 次 3。
        uncertain = self.evidence.abs().amin(1) < 1.5
        left = TRIALS // 2 - self.strong
        use_strong = (left > 0) & (uncertain | (left == TRIALS - self.t))
        level = torch.where(self.mode < 3, 1, random_level)
        level = torch.where(self.mode == 5, 2 * use_strong.long(), level)
        active = (self.mode == 2) | (self.mode >= 4)
        weight = (-self.evidence.abs()).softmax(-1)
        utility = (self.gap[self.bg] * weight[:, :, None]).sum(1)
        score = utility.view(-1, 8, 3)[self.row, :, level]
        # 强制换方向，以免在同一角度不断复现同一个预测误差。
        score.masked_fill_(torch.arange(8, device=score.device) == self.previous[:, None], -1)
        direction = torch.where(active, score.argmax(-1), random_dir)
        self.previous = direction
        self.units += level + 1
        self.strong += (level == 2).long()
        self.t += 1
        action = direction * 3 + level
        paths = self.paths[self.bg, :, action]
        pred = (paths * prior[:, :, None, None]).sum(1)
        return action, paths, pred, prior

    def observe(self, paths, seen):
        # 近似证据比。对比含该分支的混合与拿掉它后剩下的分支。
        # 使用整段均方距离，不假设十二帧模型误差彼此独立。
        dist = (paths - seen[:, None]).square().sum(-1).mean(-1)
        match = (-dist / (2 * .35 ** 2)).softmax(-1)
        suspect = match[:, 2:]
        other = (match[:, :2].sum(1, keepdim=True) * .375 + suspect.flip(1) * .25)
        delta = (.8 + .2 * suspect / other.clamp_min(1e-8)).log().clamp_max(3.2)
        learn = self.mode[:, None] != 0
        self.evidence = (self.evidence + delta * learn).clamp(-4., 6.)
        old = self.retired
        self.retired = torch.where(old, self.evidence < -1., self.evidence <= -3.)
        self.count += match * learn
        return dict(removed=self.retired & ~old, restored=old & ~self.retired,
                    evidence=self.evidence, post=self.belief(),
                    shadow=self.count / self.count.sum(1, keepdim=True))


@torch.no_grad()
def challenge(enc, net, model, n, seed, device, demo=False):
    film, speed, forces, _ = environment(n, seed, device)
    bank = Branches(model, *inputs(enc, net, film))
    for lag in TIMES[2:]:
        bank.add(lag)
    mode, bg = torch.cartesian_prod(torch.arange(len(METHODS), device=device),
                                   torch.arange(n, device=device)).T
    judge = Examiner(bank.paths[:, list(TIMES)], mode, bg)
    rng = generator(seed + 26010000)
    real = (7 + 2 * torch.randint(2, (n,), generator=rng)).to(device)
    u = torch.rand(n, TRIALS, generator=rng).to(device)
    draws = torch.where(u < .4, 3, torch.where(u < .8, 5, real[:, None]))
    noise = 2 * SIGMA * torch.randn(n, TRIALS, STEPS, 2, generator=rng).to(device)
    direction = torch.randint(8, (n, TRIALS), generator=rng).to(device)
    order = torch.rand(n, TRIALS, generator=rng).argsort(1).to(device)
    level = 2 * (order < TRIALS // 2).long()
    history = []
    for t in range(TRIALS):
        action, paths, pred, prior = judge.plan(direction[bg, t], level[bg, t])
        lag = draws[bg, t]
        actual = simulate(film[bg, -1], speed[bg], forces[action], lag)
        seen = actual + noise[bg, t]
        row = judge.observe(paths, seen)
        row.update(prior=prior, action=action)
        if demo:
            row.update(lag=lag, seen=seen, actual=actual, pred=pred, spent=judge.units * LEVELS[0])
        history.append(row)
    if not (judge.units == 2 * TRIALS).all():
        raise ValueError("试推预算不一致")
    data = combine(history, len(METHODS), n)
    truth = torch.zeros(n, 4, device=device)
    truth[:, :2] = .4
    truth[torch.arange(n, device=device), 2 + (real == 9).long()] = .2
    data["loss"] = (data["prior"] - truth[None, :, None]).square().sum(-1)
    # 在同一动作和观测上保留软计数但不撤销，单独检验撤销对预测的贡献。
    shadow = torch.cat([data["prior"][:, :, :1], data.pop("shadow")[:, :, :-1]], 2)
    data["shadowLoss"] = (shadow - truth[None, :, None]).square().sum(-1)
    return data, real, bank.start


def steps_for(data, i):
    values = {}
    for key, x in data.items():
        v = x[i, 0]
        values[key] = v.double().numpy().round(6).tolist() if v.is_floating_point() else v.tolist()
    steps = []
    for t in range(len(values["action"])):
        row = {k: v[t] for k, v in values.items()}
        d, level = ACTIONS[row["action"]].tolist()
        row["action"] = [DIRECTIONS[d], LEVELS[level]]
        if "label" in row:
            row["label"] = SCENES[row["label"]] if row["label"] >= 0 else "校准中"
        for key in ("removed", "restored"):
            if key in row:
                row[key] = [k for k, flag in zip(TIMES[2:], row[key]) if flag]
        steps.append(row)
    return steps


def replay(seed, report):
    torch.set_num_threads(2)
    model = predictor().eval()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    args = frozen_encoder()[0], frozen_gru(), model, 1, seed, "cpu"
    a, first, start = diagnose(*args, demo=True)
    b, real, _ = challenge(*args, demo=True)
    samples = [dict(change=int(first) if i else None, start=start[0].tolist(), steps=steps_for(a, i))
               for i in range(len(SCENES))]
    trial = dict(start=start[0].tolist(), real=int(real), fake=16 - int(real),
                 runs=[steps_for(b, i) for i in range(len(METHODS))])
    return dict(report, seed=seed, diagnosis=dict(report["diagnosis"], examples=samples),
                challenge=dict(report["challenge"], example=trial))


def run_experiment(seed):
    return replay(seed, json.loads((RUNS / "lesson26.json").read_text("utf8")))
