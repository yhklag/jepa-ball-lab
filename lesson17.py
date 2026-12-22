"""第十七课。用第十六课的冻结预测器比较遮挡后的多条未来。"""
import json
import math

import torch

import lesson17_world as world
from experiment import RUNS, numbers
from lesson3 import generator
from lesson12 import entropy, information
from lesson13 import measure, state
from lesson16 import codes, coefficients, learned, step
from lesson17_world import DECISION, LAST, SCREEN
from physics import RADIUS, SIZE, render

LABELS = ["碰撞", "自旋反向", "阻力增大"]
TEST, ROWS = 256, 8
CELLS = ROWS * 2
UNSEEN = (LAST - DECISION) * CELLS
DIRECTIONS = torch.arange(8) * math.pi / 4
UNIT = torch.stack((DIRECTIONS.cos(), DIRECTIONS.sin()), -1)
PUSHES = torch.cat((torch.zeros(1, 2), 1.2 * UNIT, 2.4 * UNIT))


def imagine(past, actions, panel):
    """只看入幕前的图像和校准照。每种动作保留三类 × 两时刻 × 四参数。"""
    return trajectories(past, actions, panel, *hypotheses())


def hypotheses():
    kind = torch.arange(3).repeat_interleave(8)
    when = torch.tensor([2, 3]).repeat_interleave(4).repeat(3)
    value = torch.tensor([[-56., -24., 24., 56.], [.81, .94, 1.06, 1.19],
                          [.053, .069, .086, .102]]).repeat_interleave(2, 0).flatten()
    return kind, when, value


def trajectories(past, actions, panel, kind, when, value, wind=None):
    net, _ = learned()
    x, v = (s[:, None, None, :] for s in state(past))
    spin, drag = codes(actions, panel)[:, None, None].unbind(-1)
    start = x.expand(-1, len(PUSHES), len(kind), -1)
    path = [start]
    for t in range(1, LAST + 1):
        if t == DECISION + 1:
            v = v + PUSHES[:, None, :]
        if wind is not None and t > DECISION:
            v = v + wind
        coeff = coefficients(net, torch.stack((spin, drag.expand_as(spin)), -1))[..., 0, :]
        x, v, hit = step(x, v, coeff)
        path.append(x.expand_as(start))
        spin = spin * .975 * torch.where(hit.any(-1), -.7, 1.)
        if t in (2, 3):
            v, spin, drag = world.event(v, spin, drag, kind, value, when == t)
    return torch.stack(path, -2)


def branch_likelihood(paths):
    """每条路径给各帧的 16 格及截止未见分配概率。先前没露面，才有本帧首见。"""
    x, y = paths[..., DECISION + 1:, :].unbind(-1)
    side = torch.stack((SCREEN[0] - x, x - SCREEN[1]), -1).div(.22).sigmoid()
    remain = (1 - side.sum(-1)).cumprod(-1)
    first = side * torch.nn.functional.pad(remain[..., :-1], (1, 0), value=1.)[..., None]
    edges = torch.arange(1, ROWS, device=paths.device) * (SIZE / ROWS)
    cdf = torch.special.ndtr((edges - y[..., None]) / .85)
    rows = torch.diff(torch.nn.functional.pad(cdf, (0, 1), value=1.), dim=-1,
                      prepend=torch.zeros_like(cdf[..., :1]))
    grid = (first[..., None] * rows[..., None, :]).flatten(-3)
    return torch.cat((grid, remain[..., -1:]), -1)


def likelihood(paths):
    p = branch_likelihood(paths).unflatten(2, (3, 8)).mean(3)
    # 给离散假设覆盖不好的读数留 1% 均匀误差，避免一次失配就永久归零。
    return .99 * p + .01 / (UNSEEN + 1)


def choose(gain, rng):
    active = 1 + gain[:, 1:].argmax(-1)
    random = torch.randint(1, len(PUSHES), active.shape, generator=rng)
    matched = 1 + 8 * ((active - 1) // 8) + (random - 1) % 8
    return dict(passive=torch.zeros_like(active), active=active, random=random, matched=matched)


def plan(visible, rng):
    paths = imagine(*visible)
    p = likelihood(paths)
    gain = information(torch.full((len(paths), 3), 1 / 3), p)
    return paths, p, gain, choose(gain, rng)


def camera(path):
    """球心在幕内时整球消失。只有首次露面的图像会进入格子读数。"""
    frames = path[..., DECISION + 1:, :]
    seen = ~world.hidden(frames[..., 0])
    t = seen.long().argmax(-1)
    mask = seen.any(-1)
    out = torch.full_like(t, frames.shape[-2] * CELLS)
    xy = frames[mask, t[mask]]
    x, y = measure(render(xy)).unbind(-1)
    side = (x > SIZE / 2).long()
    row = (y / (SIZE / ROWS)).long().clamp(0, ROWS - 1)
    out[mask] = t[mask] * CELLS + side * ROWS + row
    return out


def beliefs(p, reading):
    """等先验。第 t 帧仍未见时只用余下概率，首见后用联合似然替换它。"""
    by_time = p[..., :-1].unflatten(-1, (LAST - DECISION, CELLS)).sum(-1)
    future = torch.cat((by_time[..., 1:], p[..., -1:]), -1)
    survival = future.flip(-1).cumsum(-1).flip(-1)
    arrival = reading // CELLS
    seen = torch.arange(LAST - DECISION) >= arrival[..., None, None]

    def update(table, code):
        idx = code[..., None, None].expand(*code.shape, 3, 1)
        obs = table.gather(-1, idx.clamp_max(table.shape[-1] - 1))
        weights = torch.where(seen, obs, survival).transpose(-1, -2)
        posterior = weights / weights.sum(-1, keepdim=True)
        return torch.nn.functional.pad(posterior, (0, 0, DECISION + 1, 0), value=1 / 3)

    return update(p, reading), update(by_time, arrival)


def evaluate(seed, n=TEST):
    visible, secret = world.scenes(n, generator(seed))
    paths, p, gain, choices = plan(visible, generator(seed + 3100000))
    actual = world.play(secret, PUSHES)
    reading = camera(actual)
    belief, clock = beliefs(p, reading)
    return paths, gain, choices, actual, reading, belief, clock, secret[4], secret[5]


def exam(seed):
    _, gain, choices, _, reading, belief, clock, truth, _ = evaluate(1700000 + seed)
    groups = {}
    i = torch.arange(TEST)
    for name, choice in choices.items():
        post = belief[i, choice, -1]
        timed = clock[i, choice, -1]
        groups[name] = dict(accuracy=(post.argmax(-1) == truth).float().mean().item(),
                            clock=(timed.argmax(-1) == truth).float().mean().item(),
                            bits=gain[i, choice].mean().item(), entropy=entropy(post).mean().item(),
                            absent=(reading[i, choice] == UNSEEN).float().mean().item(),
                            logLoss=-post[i, truth].log2().mean().item())
    return dict(n=TEST, prior=1 / 3, groups=groups)


def run_experiment(seed):
    torch.set_num_threads(2)
    paths, gain, choices, actual, reading, belief, clock, truth, when = evaluate(seed, 1)
    actions = []
    for j, push in enumerate(PUSHES):
        frame, cell = divmod(int(reading[0, j]), CELLS)
        seen = frame < LAST - DECISION
        actions.append(dict(push=numbers(push), bits=gain[0, j].item(),
                            branches=numbers(paths[0, j].unflatten(0, (3, 8))),
                            actual=numbers(actual[0, j]), belief=numbers(belief[0, j]),
                            clock=numbers(clock[0, j]), entropy=numbers(entropy(belief[0, j])),
                            visibleAt=frame + DECISION + 1 if seen else None,
                            side=("左" if cell < ROWS else "右") if seen else None,
                            band=cell % ROWS + 1 if seen else None))
    return dict(seed=seed, size=SIZE, radius=RADIUS, screen=SCREEN, decision=DECISION, last=LAST,
                labels=LABELS, truth=int(truth[0]), eventFrame=int(when[0]), actions=actions,
                groups={k: int(v[0]) for k, v in choices.items()}, exam=exam(seed))


if __name__ == "__main__":
    result = run_experiment(69)
    (RUNS / "lesson17.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(result["exam"])
