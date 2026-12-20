"""第十四课。用新观测决定是否扩展变量表，再检验自动生成的方程。"""

from functools import lru_cache
from itertools import combinations_with_replacement
import json
import math

import torch

from experiment import RUNS, TEST_SIZE, errors, numbers
from lesson3 import generator
from lesson5 import history, predict
from lesson5_world import ACTIONS
from lesson12 import RULES, execute, models
import lesson13 as old
from lesson14_world import bend, secret
from physics import FUTURE, RADIUS, SIZE, render

PREFIX, LIMIT = 4, .08
BATCH = 16


def library(degree):
    """只在旧表不够时调用。乘法交换律消除重复，索引沿用第十三课。"""
    return [term for d in range(2, degree + 1)
            for term in combinations_with_replacement(range(1, 5), d)]


def features(x, v, terms):
    z = old.basis(x, v)
    if not terms:
        return z
    return torch.cat([z, *(z[..., list(t)].prod(-1, keepdim=True) for t in terms)], -1)


def simulate(pos, speed, push, weights, terms, steps=FUTURE):
    v = speed + push
    path = []
    for _ in range(steps):
        v = v + features(pos, v, terms) @ weights
        pos = pos + v
        wall = pos.clamp(RADIUS, SIZE - RADIUS)
        v = torch.where(pos != wall, -v, v)
        pos = 2 * wall - pos
        path.append(pos)
    return torch.stack(path, -2)


def fit(data, terms):
    """沿用一项或两项、两个输出。对扩展后的所有结构并行求解。"""
    if not terms:
        return old.propose(data)
    x, v, observed = data
    positions = torch.cat((x[:, None], observed), 1)
    velocities = torch.cat((v[:, None], positions.diff(dim=1)), 1)
    design = features(positions[:, :-1], velocities[:, :-1], terms).cumsum(1).cumsum(1)
    target = observed - x[:, None] - v[:, None] * torch.arange(1, PREFIX + 1)[:, None]
    a = design.flatten(0, 1).double()
    # 三角表的对角表示单项。用空列补齐便于批量求解。
    n = a.size(1)
    i, j = torch.triu_indices(n, n)
    pairs = torch.stack((a[:, i], a[:, j] * (i != j)), -1).transpose(0, 1)
    trans = pairs.transpose(1, 2)
    coeff = torch.linalg.solve(trans @ pairs + .001 * torch.eye(2),
                               trans @ target.flatten(0, 1).double()).float()
    laws = x.new_zeros(len(i), n, 2)
    rows = torch.arange(len(i))
    laws[rows, i] = coeff[:, 0]
    laws[rows, j] += coeff[:, 1]
    paths = simulate(x, v, torch.zeros_like(v), laws, terms, PREFIX)
    losses = errors(paths, observed).mean((1, 2))
    # 两项的结构要多改善 0.005 像素才值得保留。
    order = (losses + .005 * (i != j)).argsort()
    return laws[order], losses[order]


def pushes():
    # 从静止开始，八条轴各做正反、轻重四次实验。
    return torch.tensor([[ACTIONS[1 + a + b] for b in (16, 24, 48, 56)]
                         for a in range(8)])


def contrast(delta):
    return (delta[..., 2:, :].mean(-2) - delta[..., :2, :].mean(-2)).norm(dim=-1)


def design(weights, terms):
    actions = pushes()
    pos = torch.full_like(actions, SIZE / 2)
    changes = features(pos, actions, terms) @ weights
    gaps = contrast(changes)
    return gaps, int(gaps.argmax())


def opening(n, seed):
    # 覆盖正反方向和多种速率。前四帧内，无墙面反弹干扰拟合。
    rng = generator(seed)
    u = torch.rand(n, 4, generator=rng)
    pos = 13 + 6 * u[:, :2]
    phase = (torch.arange(n) % BATCH + u[:, 2]) * 2 * math.pi / BATCH
    speed = (.55 + .85 * u[:, 3:]) * torch.stack((phase.cos(), phase.sin()), 1)
    return pos, speed, torch.zeros_like(pos)


@torch.no_grad()
def residuals(start, video, nets):
    encoder = models()[0]
    pos, speed, push = start
    z = encoder.encode(render(history(pos, speed)))
    target = encoder.encode(video)
    return torch.stack([(predict(net, z, push) - target).square().mean((1, 2))
                        for net in nets], 1)


@lru_cache(maxsize=1)
def familiar():
    # 第六个预测器使用第十三课已经保存的模型。新开场分布需要重新校准。
    nets = [*models()[1], old.load_sixth()]
    limits = []
    for i, net in enumerate(nets):
        start = opening(64 * BATCH, 22000 + i)
        xy = (execute(*start, list(RULES.values())[i]) if i < len(RULES)
              else old.turning(*start, old.secret(73)))
        mse = residuals(start, render(xy), [net]).view(-1, BATCH).mean(1)
        limits.append(mse.quantile(.99))
    return nets, torch.stack(limits)


def names(terms):
    atoms = ("", "(x−16)", "(y−16)", "vx", "vy")
    return [*old.TERMS, *("·".join(atoms[i] for i in t) for t in terms)]


def describe(w, terms):
    return {label: numbers(row) for label, row in zip(names(terms), w) if row.abs().sum()}


def test_axis(watch, index, baseline, weights, terms):
    push = pushes()[index]
    pos, v = torch.full_like(push, SIZE / 2), torch.zeros_like(push)
    before = simulate(pos, v, push, baseline, [], PREFIX)
    after = simulate(pos, v, push, weights, terms, PREFIX)
    # 固定两套预测后，仅取得这四次推力的视频。从第一帧的位移中扣掉推力。
    actual = old.measure(watch(pos, v, push)[:, :PREFIX])
    delta = actual[:, 0] - pos - push
    return dict(index=index, push=numbers(push), delta=numbers(delta), gap=contrast(delta).item(),
                old=errors(before, actual).mean().item(), new=errors(after, actual).mean().item(),
                predictions=numbers(torch.stack((before, after))), actual=numbers(actual))


def explore(watch, seed):
    """输入是返回视频的黑盒，搜索端不接收出题公式、作用方向或系数。"""
    start = opening(BATCH, 23000000 + seed)
    video = watch(*start)
    nets, limits = familiar()
    scores = residuals(start, video, nets).mean(0)
    result = dict(scores=numbers(scores), limits=numbers(limits),
                  alarm=bool((scores > limits).all()), levels=[], passed=False)
    if not result["alarm"]:
        return result, None
    data = old.observation(render(history(*start[:2])), start[2], video)
    gate = opening(BATCH, 24000000 + seed)
    past = render(history(*gate[:2]))
    x, v, observed = old.observation(past, gate[2], watch(*gate))
    for degree in (1, 2, 3):
        terms = [] if degree == 1 else library(degree)
        laws, losses = fit(data, terms)
        paths = simulate(x, v, gate[2], laws, terms, PREFIX)
        checks = errors(paths, observed).mean((1, 2))
        ok = (checks < LIMIT).nonzero().flatten()
        # 先查是否有合格解释，再取其中拟合排名最高的。诊断集只筛选，不回归。
        i = int(ok[0]) if len(ok) else 0
        w = laws[i]
        result["levels"].append(dict(degree=degree, variables=names(terms), count=len(laws),
                                     passed=len(ok), best=checks.min().item(), fit=losses[i].item(),
                                     error=checks[i].item(), weights=describe(w, terms)))
        if degree == 1:
            baseline = w
            result["sample"] = dict(past=numbers(old.measure(past)[0]), actual=numbers(observed[0]),
                                    predictions=[numbers(paths[i, 0])])
        if len(ok):
            if degree == 1:
                result["sufficient"] = True
                return result, None
            result["sample"]["predictions"].append(numbers(paths[i, 0]))
            break
    else:
        return result, None

    gaps, chosen = design(w, terms)
    random_index = int(torch.randint(8, (), generator=generator(25000000 + seed)))
    result["gaps"] = numbers(gaps)
    result["active"] = test_axis(watch, chosen, baseline, w, terms)
    result["random"] = test_axis(watch, random_index, baseline, w, terms)
    # 两次实验都不回填。验证和考试开场互不重用。
    check = old.questions(48, 26000000 + seed)
    seen = old.state(render(history(*check[:2])))
    prior = simulate(*seen, check[2], baseline, [])
    candidate = simulate(*seen, check[2], w, terms)
    measured = old.measure(watch(*check))
    previous, new = old.mean_end(prior, measured), old.mean_end(candidate, measured)
    result["check"] = dict(count=len(measured), old=previous, new=new)
    result["passed"] = result["active"]["new"] < LIMIT and old.admissible(new, [previous])
    return result, (baseline, w, terms)


def exam(start, truth, baseline, w, terms):
    """封存开场只计分。网络基线取整卷最优的一份权重。"""
    pos, speed, push = start
    past = render(history(pos, speed))
    seen = old.state(past)
    paths, _ = old.forecasts(start, {}, familiar()[0][-1])
    neural = [old.mean_end(p, truth) for p in paths]
    best = neural.index(min(neural))
    guesses = [paths[best], simulate(*seen, push, baseline, []), simulate(*seen, push, w, terms)]
    scores = [old.mean_end(p, truth) for p in guesses]
    samples = [dict(past=numbers(old.measure(past[i])), actual=numbers(truth[i]),
                    predictions=[numbers(p[i]) for p in guesses]) for i in range(4)]
    return dict(count=len(pos), scores=scores, neural=neural, best=best, samples=samples)


def run_experiment(seed):
    models()
    torch.set_num_threads(2)
    axis, k = secret(seed)

    def watch(*start):
        return render(bend(*start, axis, k))

    result, law = explore(watch, seed)
    if law is not None:
        start = old.questions(TEST_SIZE, 27000000 + seed)
        result["exam"] = exam(start, bend(*start, axis, k), *law)
    # 平行对照使用相同开场。反向转弯由旧变量表示得了。
    control, _ = explore(lambda *s: render(old.turning(*s, -old.secret(73))), seed)
    result["control"] = dict(alarm=control["alarm"], levels=control["levels"])
    result.update(seed=seed, limit=LIMIT, axis=axis, k=k)
    return result


if __name__ == "__main__":
    data = run_experiment(73)
    (RUNS / "lesson14.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
