"""第十三课。拒绝旧解释，从画面拟合稀疏方程，主动检验，再训练第六个预测器。"""

from copy import deepcopy
from functools import lru_cache
from itertools import combinations
import json
import math

import torch
from torch.nn import functional as F

from experiment import RUNS, TEST_SIZE, errors, numbers
from lesson3 import generator
from lesson4 import decode
from lesson5 import history, openings, predict, predictor
from lesson5_world import ACTIONS
from lesson12 import RULES, execute, models
from lesson13_world import secret, turning
from physics import FUTURE, RADIUS, SIZE, render

BATCH, PREFIX, TRIALS = 8, 4, 2
TERMS = ("1", "x−16", "y−16", "vx", "vy", "|v|vx", "|v|vy")
WEIGHTS = RUNS / "lesson13.pt"


def survey(n, rng):
    """初始观测刻意只覆盖窄速度范围，让不同解释有机会同时成立。"""
    u = torch.rand(n, 4, generator=rng)
    pos = 12 + 8 * u[:, :2]
    speed = torch.tensor([.75, 0.]) + (u[:, 2:] - .5) * .06
    return pos, speed, torch.zeros_like(pos)


def measure(images):
    """从灰度图亮度质心读数。连续帧用于测速度，没有模拟器的速度标签。"""
    grid = torch.arange(SIZE) + .5
    mass = images.sum((-2, -1))
    return torch.stack((images.sum(-2) @ grid, images.sum(-1) @ grid), -1) / mass[..., None]


def state(past):
    pts = measure(past)
    speed = (pts * torch.tensor([-3., -1., 1., 3.])[:, None]).sum(1) / 10
    return pts.mean(1) + 1.5 * speed, speed


@torch.no_grad()
def old_scores(start, future):
    encoder, nets, _, _ = models()
    pos, speed, action = start
    z = encoder.encode(render(history(pos, speed)))
    target = encoder.encode(future)
    return torch.stack([(predict(net, z, action) - target).square().mean((1, 2))
                        for net in nets], 1)


@lru_cache(maxsize=1)
def thresholds():
    """每个旧模型在自己熟悉的独立视频上标定 8 段平均误差的第 99 百分位。"""
    encoder, nets, _, _ = models()
    limits = []
    for i, (net, rule) in enumerate(zip(nets, RULES.values())):
        start = survey(128 * BATCH, generator(13001 + i))
        pos, speed, action = start
        with torch.no_grad():
            z = encoder.encode(render(history(pos, speed)))
            target = encoder.encode(render(execute(*start, rule)))
            mse = (predict(net, z, action) - target).square().mean((1, 2))
            limits.append(mse.view(-1, BATCH).mean(1).quantile(.99))
    return torch.stack(limits)


def reject(scores):
    return bool((scores > thresholds()).all())


def basis(x, v):
    one = torch.ones_like(x[..., :1])
    return torch.cat((one, x - SIZE / 2, v, v.norm(dim=-1, keepdim=True) * v), -1)


def simulate(pos, speed, push, weights, steps=FUTURE):
    """只用候选方程与已知场地边界外推。支持多组假设同时试算。"""
    v = speed + push
    path = []
    for _ in range(steps):
        v = v + basis(pos, v) @ weights
        pos = pos + v
        wall = pos.clamp(RADIUS, SIZE - RADIUS)
        v = torch.where(pos != wall, -v, v)
        pos = 2 * wall - pos
        path.append(pos)
    return torch.stack(path, -2)


def observation(past, action, future):
    pos, speed = state(past)
    return pos, speed + action, measure(future[:, :PREFIX])


def propose(data):
    """对每个一项或两项组合，解出两个方向的系数，再按短轨迹预测误差排序。"""
    x, v, observed = data
    # 经过 t 帧，额外位移是历次加速度的两次累加，避免直接用带噪二阶差分作标签。
    positions = torch.cat((x[:, None], observed), 1)
    velocities = torch.cat((v[:, None], positions.diff(dim=1)), 1)
    design = basis(positions[:, :-1], velocities[:, :-1]).cumsum(1).cumsum(1)
    target = observed - x[:, None] - v[:, None] * torch.arange(1, PREFIX + 1)[:, None]
    cols = range(len(TERMS))
    supports = list(combinations(cols, 1)) + list(combinations(cols, 2))
    laws = x.new_zeros(len(supports), len(TERMS), 2)
    for i, terms in enumerate(supports):
        a = design.flatten(0, 1)[:, list(terms)]
        laws[i, list(terms)] = torch.linalg.solve(
            a.T @ a + .001 * torch.eye(len(terms)), a.T @ target.flatten(0, 1))
    paths = simulate(x, v, torch.zeros_like(v), laws, PREFIX)
    score = errors(paths, observed).mean((1, 2))
    order = score.argsort()
    return laws[order], score[order]


def design(past, laws):
    """在新开场比较三种主要解释。最大化最接近的两条轨迹之间的末帧距离。"""
    pos, speed = state(past)
    actions = torch.tensor(ACTIONS)
    paths = simulate(pos.expand_as(actions), speed, actions, laws[:3], PREFIX)
    ends = paths[:, :, -1]
    gap = torch.stack([errors(ends[i], ends[j]) for i, j in combinations(range(3), 2)]).amin(0)
    return paths, gap, int(gap.argmax())


def investigate(watch, seed):
    """watch 是只返回灰度视频的实验装置。此处没有真实规律和转角。"""
    rng = generator(12000000 + seed)
    start = survey(BATCH, rng)
    video = watch(*start)
    scores = old_scores(start, video).mean(0)
    initial_paths, _ = forecasts(start, {})
    past = render(history(*start[:2]))
    sample = dict(past=numbers(measure(past)[0]), actual=numbers(measure(video)[0]),
                  predictions=[numbers(path[0]) for path in initial_paths])
    result = dict(scores=numbers(scores), limits=numbers(thresholds()), alarm=reject(scores),
                  survey=sample)
    if not result["alarm"]:
        return result, {}

    data = observation(past, start[2], video)
    laws, fit = propose(data)
    estimates = {"initial": laws[0]}
    # 两组独立记账。每次都拿同一开场，只有主动组用三条假设选动作。
    trials = [(14 + 4 * torch.rand(1, 2, generator=rng), openings(1, rng)[1])
              for _ in range(TRIALS)]
    actions = torch.tensor(ACTIONS)
    for strategy in ("active", "random"):
        evidence = data
        candidates, losses = laws, fit
        records = []
        for pos, speed in trials:
            images = render(history(pos, speed))
            paths, gaps, best = design(images, candidates)
            chosen = best if strategy == "active" else int(torch.randint(1, len(actions), (), generator=rng))
            push = actions[chosen:chosen + 1]
            # 先固定预测和推力，再观察这一次的真实结果。未选动作不访问装置。
            shot = observation(images, push, watch(pos, speed, push))
            anticipated = paths[:, chosen]
            errors_now = errors(anticipated, shot[2]).mean(1)
            records.append(dict(past=numbers(measure(images)[0]), action=chosen,
                                gap=numbers(gaps), laws=numbers(candidates[:3]),
                                fit=numbers(losses[:3]), predictions=numbers(anticipated),
                                actual=numbers(shot[2][0]), errors=numbers(errors_now)))
            evidence = tuple(torch.cat(pair) for pair in zip(evidence, shot))
            candidates, losses = propose(evidence)
        estimates[strategy] = candidates[0]
        result[strategy] = records
    result["supports"] = {key: w.abs().sum(1).nonzero().flatten().tolist()
                          for key, w in estimates.items()}
    if result["supports"]["active"] == [3, 4]:
        # 仅解释线性速度映射，取与其最接近的平面转角和速率变化范围。
        matrix = torch.eye(2) + estimates["active"][3:5]
        result["rotation"] = math.degrees(math.atan2(matrix[0, 1] - matrix[1, 0], matrix.trace()))
        result["speedRange"] = numbers(torch.linalg.svdvals(matrix).sort().values)
    return result, estimates


def questions(n, seed):
    rng = generator(seed)
    pos, speed = openings(n, rng)
    return pos, speed, torch.tensor(ACTIONS)[torch.randint(len(ACTIONS), (n,), generator=rng)]


def admissible(error, old):
    return all(math.isfinite(x) for x in [error, *old]) and error < min(RADIUS, min(old) / 2)


@torch.no_grad()
def forecasts(start, laws, sixth=None):
    encoder, nets, probe, _ = models()
    pos, speed, push = start
    past = render(history(pos, speed))
    z = encoder.encode(past)
    heads = nets if sixth is None else [*nets, sixth]
    neural = [decode(predict(net, z, push), probe) for net in heads]
    perceived = state(past)
    symbolic = {k: simulate(*perceived, push, w) for k, w in laws.items()}
    return neural, symbolic


def mean_end(path, target):
    return errors(path[:, -1], target[:, -1]).mean().item()


def distill(weights, seed):
    """教师仅为发现的方程。蒸馏函数拿不到真实装置，也拿不到验证集或考卷。"""
    encoder, nets, _, _ = models()
    net = deepcopy(nets[0]).requires_grad_(True).train()
    steps, batch = 800, 80
    opt = torch.optim.AdamW(net.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    rng = generator(15000000 + seed)
    actions = torch.tensor(ACTIONS)
    losses = []
    for step in range(steps):
        pos, speed = openings(batch, rng)
        push = actions[torch.randint(len(actions), (batch,), generator=rng)]
        with torch.no_grad():
            simulated = simulate(pos, speed, push, weights)
            z = encoder.encode(render(history(pos, speed)))
            target = encoder.encode(render(simulated))
        loss = F.mse_loss(predict(net, z, push), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step in (0, 49, 99, 199, steps - 1):
            losses.append([step + 1, loss.item()])
    return net.eval().requires_grad_(False), losses


def validate(watch, seed, estimates):
    """独立验证视频仅做通过/拒绝，不用于回归或参数更新。"""
    start = questions(48, 14000000 + seed)
    neural, symbolic = forecasts(start, estimates)
    observed = measure(watch(*start))
    old = [mean_end(path, observed) for path in neural]
    error = mean_end(symbolic["active"], observed)
    result = dict(old=old, formula=error if math.isfinite(error) else None,
                  count=len(observed), passed=admissible(error, old), admitted=False)
    if not result["passed"]:
        return result, None
    net, losses = distill(estimates["active"], seed)
    paths, _ = forecasts(start, {}, net)
    score = mean_end(paths[-1], observed)
    result.update(sixth=score if math.isfinite(score) else None,
                  losses=losses, admitted=admissible(score, old))
    return result, net if result["admitted"] else None


def exam(truth, seed, estimates, net):
    """封存的 256 题只计分。旧模型按整份考卷取最佳，不能逐题换人。"""
    start = questions(TEST_SIZE, 16000000 + seed)
    neural, symbolic = forecasts(start, estimates, net)
    xy = truth(*start)
    # 在这个出题世界中，碰壁前速率不变，越墙折返会缩短两帧间的直线距离。
    delta = torch.cat((start[0][:, None], xy), 1).diff(dim=1).norm(dim=-1)
    hits = (delta < (start[1] + start[2]).norm(dim=1, keepdim=True) - 1e-4).any(1)
    old = [mean_end(p, xy) for p in neural[:len(RULES)]]
    best = old.index(min(old))
    paths = {"old": neural[best], "formula": symbolic["active"]}
    if net is not None:
        paths["sixth"] = neural[-1]
    scores = {k: dict(all=mean_end(p, xy), hit=mean_end(p[hits], xy[hits]) if hits.any() else None)
              for k, p in paths.items()}
    # 对弱假设只比较前四帧，避免把短时拟合误当成稳定的长程模拟器。
    early = {k: errors(p[:, :PREFIX], xy[:, :PREFIX]).mean().item() for k, p in symbolic.items()}
    samples = []
    for mask in (~hits, hits):
        if mask.any():
            i = int(mask.nonzero()[0])
            samples.append(dict(hit=bool(hits[i]), past=numbers(history(*start[:2])[i]),
                                actual=numbers(xy[i]), paths={k: numbers(p[i]) for k, p in paths.items()}))
    return dict(count=TEST_SIZE, collisions=int(hits.sum()), best=best, old=old,
                scores=scores, early=early, samples=samples)


def run_experiment(seed, *, save=False):
    models()
    torch.set_num_threads(2)
    angle = secret(seed)

    def truth(pos, speed, push):
        return turning(pos, speed, push, angle)

    def watch(pos, speed, push):
        return render(truth(pos, speed, push))

    result, estimates = investigate(watch, seed)
    start = survey(BATCH, generator(12000000 + seed))
    controls = [reject(old_scores(start, render(execute(*start, rule))).mean(0))
                for rule in RULES.values()]
    result.update(seed=seed, actions=ACTIONS, terms=TERMS, controls=controls)
    if estimates:
        check, sixth = validate(watch, seed, estimates)
        result.update(weights=numbers(estimates["active"]), check=check)
        if check["passed"]:
            result["exam"] = exam(truth, seed, estimates, sixth)
        if save and sixth is not None:
            torch.save(dict(predictor=sixth.state_dict(), formula=estimates["active"], seed=seed), WEIGHTS)
    # 只在所有判断完成后向读者揭晓出题规律。
    result["angle"] = math.degrees(angle)
    return result


def load_sixth():
    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net = predictor()
    net.load_state_dict(saved["predictor"])
    return net.eval().requires_grad_(False)


if __name__ == "__main__":
    data = run_experiment(73, save=True)
    (RUNS / "lesson13.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
