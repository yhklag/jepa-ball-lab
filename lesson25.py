"""第二十五课。预测、观测、提出、复验、更新。任何更改都从下一推起算。"""
import json

import torch
from torch import nn

from experiment import RUNS
from lesson4 import frozen_encoder
from lesson21 import WIDTH, frozen_gru
from lesson21_world import DIRECTIONS, LEVELS
from lesson23_world import ACTIONS
from lesson24 import inputs
from lesson24_world import LAGS
from lesson25_world import ROUNDS, SCENARIOS, STEPS, environment, simulate

WEIGHTS = RUNS / "lesson25.pt"
METHODS = ("冻结旧律", "累计更新", "近期加权", "报警重探", "扩展随机验证", "扩展主动验证")
WARMUP = 16


def predictor():
    # 输入没有延迟编号。网络只学习从当前状态出发，自由滑行或立即受推之后怎么运动。
    return nn.Sequential(nn.Linear(WIDTH + 6, 192), nn.SiLU(), nn.Linear(192, 192),
                         nn.SiLU(), nn.Linear(192, 2 * STEPS), nn.Unflatten(-1, (STEPS, 2)))


class Branches:
    """复用同一段动力学。未提议的时刻没有轨迹模板，缓存不能让别的对局启用分支。"""

    def __init__(self, model, features, start):
        self.model = model
        self.features = features
        self.start = start
        neutral = features[:, 0].clone()
        neutral[:, -2:] = 0
        self.free = start[:, None] + model(neutral)
        self.paths = start.new_zeros(len(start), STEPS, len(ACTIONS), STEPS, 2)
        self.built = set()
        for lag in LAGS:
            self.add(lag)

    def add(self, lag):
        if lag in self.built:
            return
        x = self.features.clone()
        anchor = self.start
        if lag:
            anchor = self.free[:, lag - 1]
            previous = self.free[:, lag - 2] if lag > 1 else self.start
            x[:, :, -6:-4] = anchor[:, None] / 8 - 2
            x[:, :, -4:-2] = (anchor - previous)[:, None]
            self.paths[:, lag, :, :lag] = self.free[:, None, :lag]
        self.paths[:, lag, :, lag:] = anchor[:, None, None] + self.model(x)[:, :, :STEPS - lag]
        self.built.add(lag)


def deviation(seen, free):
    # 持续两帧才提出时刻。最后一帧刚开始变动，当前视频还不足以确认。
    dist = (seen - free).norm(dim=-1)
    crossing = (dist[:, :-1] > .85) & (dist[:, 1:] > 1.)
    return torch.where(crossing.any(1), crossing.long().argmax(1), -1)


def normalize(counts):
    return counts / counts.sum(-1, keepdim=True)


class Tracker:
    """各环境、策略和开场批量运行。只持有预测模板、已知分支和过去的证据。"""

    def __init__(self, bank, mode, bg):
        self.bank, self.mode, self.bg = bank, mode, bg
        self.row = torch.arange(len(bg), device=bg.device)
        self.known = torch.zeros(len(bg), STEPS, device=bg.device, dtype=torch.bool)
        self.known[:, list(LAGS)] = True
        self.count = self.known.float()
        self.ref = normalize(self.count)
        self.cusum = self.count.new_zeros((len(bg), 3))
        self.alternatives = self.count.new_tensor([.15, .5, .85])
        self.unexplained = torch.zeros_like(bg)
        self.cooldown = torch.zeros_like(bg)
        self.pending = torch.full_like(bg, -1)
        self.original = torch.full_like(bg, -1)
        self.ttl = torch.zeros_like(bg)
        self.t = 0

    def plan(self, random):
        # 重探时，选择能最大程度拉开候选与竞争分支的动作。复验还要换方向。
        prior = normalize(self.count)
        pending = self.pending >= 0
        active = ((self.mode >= 3) & (self.cooldown > 6) & ~pending) | (
            (self.mode == 5) & pending)
        top = prior.argmax(1)
        main = torch.where(pending, self.pending, top)
        # 概率退化到单点时，用另一条旧规律作对照，避免选到未建模的槽位。
        other_score = prior.clone()
        other_score[:, 3:6:2] += 1e-6
        other = other_score.masked_fill(~self.known, -1).scatter(1, main[:, None], -1).argmax(1)
        paths = self.bank.paths
        contrast = paths[self.bg, main] - paths[self.bg, other]
        utility = contrast.square().mean((-2, -1))
        directions = torch.arange(len(ACTIONS), device=random.device) // 3
        repeat = directions == self.original[:, None] // 3
        action = torch.where(active, utility.masked_fill(repeat & pending[:, None], -1).argmax(1), random)
        options = paths[self.bg, :, action]
        pred = (options * prior[:, :, None, None]).sum(1)
        return prior, action, active, pred

    def observe(self, action, seen):
        bank, bg, row = self.bank, self.bg, self.row
        self.t += 1
        # 第一次越限只是线索。先要求所有旧解释都很差，再检验候选的整段拟合。
        options = bank.paths[bg, :, action]
        errors = (options - seen[:, None]).square().sum(-1).mean(-1).sqrt()
        best, winner = errors.masked_fill(~self.known, torch.inf).min(-1)
        poor = best > .75
        guess = deviation(seen, bank.free[bg])
        eligible = (self.mode >= 4) & poor & (guess >= 0) & ~self.known[row, guess.clamp_min(0)]
        self.evidence = dict(best=best, guess=torch.full_like(guess, -1), fit=torch.zeros_like(best))
        if self.t <= WARMUP:
            self.count[row, winner] += 1
            if self.t == WARMUP:
                # 用最初16轮判别旧环境。只比较上节的三类旧规律。
                old = self.count.new_tensor([[1., 0., 0.], [0., 0., 1.], [0., .5, .5]])
                freq = normalize(self.count[:, list(LAGS)] - 1)
                # 少量误读不应把固定环境改判成随机。允许每类约千分之二的错读。
                fit = (freq @ (.994 * old + .002).log().T).argmax(-1)
                self.ref.zero_()
                self.ref[:, list(LAGS)] = old[fit]
                self.count = self.ref * WARMUP
            return torch.zeros_like(poor), self.pending.clone(), self.pending.clone()

        # 分支由观测触发构造。缓存仅节省重复计算，各局有独立的提议和准入条件。
        for lag in guess[eligible].unique().tolist():
            bank.add(lag)
        new_path = bank.paths[bg, guess.clamp_min(0), action]
        error = (new_path - seen).square().sum(-1).mean(-1).sqrt()
        self.evidence.update(guess=torch.where(eligible, guess, -1), fit=torch.where(eligible, error, 0.))
        candidate = eligible & (error < .62) & (error < .68 * best)
        confirm = candidate & (guess == self.pending) & (action // 3 != self.original // 3)
        add = candidate & (self.pending < 0)
        self.pending = torch.where(add, guess, self.pending)
        self.original = torch.where(add, action, self.original)
        self.ttl = torch.where(add, 14, self.ttl - 1)
        self.pending = torch.where(confirm | (self.ttl <= 0), -1, self.pending)
        self.known[row[confirm], guess[confirm]] = True

        # 已知时间的频率变化与陌生轨迹是两类证据，分别累计。
        p = self.ref[:, 3:4].clamp(.01, .99)
        yes = winner[:, None] == 3
        ratio = torch.where(yes, self.alternatives / p, (1 - self.alternatives) / (1 - p))
        self.cusum = (self.cusum + torch.where(poor[:, None], 0., ratio.log())).clamp_min(0)
        self.unexplained = (self.unexplained + torch.where(best > 1.1, 3, -1)).clamp(0, 8)
        alarm = (self.mode >= 3) & (self.cooldown == 0) & (
            (self.cusum.amax(1) >= 7.) | (self.unexplained >= 5))
        self.cooldown = torch.where(alarm, 12, (self.cooldown - 1).clamp_min(0))
        self.cusum[alarm] = 0
        self.unexplained[alarm] = 0

        # 冻结、长期累计、指数遗忘。报警时降低旧样本的权重，不追改当前预测。
        self.count *= torch.where(self.mode[:, None] >= 2, .94, 1.)
        self.count[alarm] = 3 * normalize(self.count[alarm])
        update = (self.mode > 0) & ~poor
        self.count[row[update], winner[update]] += 1
        self.count[row[confirm], guess[confirm]] += 2
        reset = self.cooldown == 1
        self.ref[reset] = normalize(self.count[reset])
        self.cusum[reset] = 0
        self.unexplained[reset] = 0
        return alarm, torch.where(add, guess, -1), torch.where(confirm, guess, -1)


@torch.no_grad()
def stream(enc, net, model, n, seed, device, demo=False):
    film, speed, forces, tape = environment(n, seed, device)
    prob, draw, noise, random, first, second = tape
    bank = Branches(model, *inputs(enc, net, film))
    shape = len(SCENARIOS), len(METHODS), n
    scenario, mode, bg = torch.cartesian_prod(*(torch.arange(k, device=device) for k in shape)).T
    tracker = Tracker(bank, mode, bg)
    history = []
    for t in range(ROUNDS):
        prior, action, active, pred = tracker.plan(random[bg, t])
        # 抽签结果只在完成预测和选动作之后交给模拟器。
        lag = draw[scenario, bg, t]
        actual = simulate(film[bg, -1], speed[bg], forces[action], lag)
        seen = actual + noise[bg, t]
        alarm, proposal, confirm = tracker.observe(action, seen)
        row = dict(prior=prior, alarm=alarm, active=active, action=action,
                   confirm=confirm, proposal=proposal)
        if demo:
            row.update(**tracker.evidence, post=normalize(tracker.count),
                       pending=tracker.pending, known=tracker.known.clone(),
                       pred=pred, actual=actual, seen=seen)
        history.append(row)
    record = {k: torch.stack([s[k] for s in history], 1).view(*shape, ROUNDS, *v.shape[1:])
              for k, v in history[0].items()}
    record["loss"] = (record["prior"] - prob[:, None]).square().sum(-1)
    if not demo:
        # 新试题采用同一开场、同一中等力度动作，比较六种策略的预测均值。
        # 所有预测已锁定，物理答案与旧观测都不会被重新用于试推。
        action = torch.arange(n, device=device) % 8 * 3 + 1
        delays = torch.arange(STEPS, device=device)
        truth = simulate(film[:, -1, None], speed[:, None], forces[action, None], delays)
        branches = bank.paths[torch.arange(n, device=device), :, action]
        expected = torch.einsum("sntd,ndij->sntij", prob, truth)
        forecast = torch.einsum("smntd,ndij->smntij", record["prior"], branches)
        record["trajectory"] = (forecast - expected[:, None]).norm(dim=-1).mean(-1)
    return record, tape, bank.start


def replay(seed, report, weights):
    torch.set_num_threads(2)
    model = predictor().eval()
    model.load_state_dict(weights)
    record, tape, start = stream(frozen_encoder()[0], frozen_gru(), model, 1, seed, "cpu", demo=True)
    prob, lag, _, _, first, second = tape
    examples = []
    for i, changes in enumerate(([], [int(first)], [int(first)], [int(first), int(second)])):
        runs = []
        for m in range(len(METHODS)):
            traces = {}
            for key, value in record.items():
                v = value[i, m, 0]
                traces[key] = v.double().numpy().round(5).tolist() if v.is_floating_point() else v.tolist()
            steps = []
            for t in range(ROUNDS):
                row = {k: v[t] for k, v in traces.items()}
                d, level = ACTIONS[row["action"]].tolist()
                row.update(action=[DIRECTIONS[d], LEVELS[level]], lag=int(lag[i, 0, t]),
                           truth=prob[i, 0, t].double().numpy().round(5).tolist(),
                           known=[j for j, on in enumerate(row["known"]) if on])
                for key in ("pending", "proposal", "confirm", "guess"):
                    if row[key] < 0:
                        row[key] = None
                if row["guess"] is None:
                    row["fit"] = None
                steps.append(row)
            runs.append(steps)
        examples.append(dict(start=start[0].tolist(), changes=changes, runs=runs))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    report = json.loads((RUNS / "lesson25.json").read_text("utf8"))
    return replay(seed, report, torch.load(WEIGHTS, map_location="cpu", weights_only=True))
