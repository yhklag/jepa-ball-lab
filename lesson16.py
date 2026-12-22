"""第十六课。动态自旋和阻力的联合估计。出题器的隐状态限于事后评分。"""
import json
import math
from functools import lru_cache

import torch
from torch import nn

import lesson16_world as world
from experiment import RUNS, numbers
from lesson3 import generator
from lesson5 import history
from lesson6 import load_model
from lesson13 import measure, state
from physics import SIZE, RADIUS, render

WEIGHTS = RUNS / "lesson16.pt"
HORIZON = 6
TEST = 256
SPIN = torch.linspace(-1.5, 1.5, 41)
DRAG = torch.linspace(0, .16, 21)
METHODS = ("online", "fixed", "spinOnly")


def dimension(data):
    z = data.flatten(1)
    power = torch.linalg.svdvals(z - z.mean(0)).square()
    if power.sum() / len(z) < 1e-7:
        return 0, 0.
    fraction = power.cumsum(0) / power.sum()
    return 1 + int((fraction < .95).sum()), float(fraction[1])


def codes(actions, images):
    """从同一隐状态下的八次试射读转角与相对速损。8 度定义自旋单位。"""
    delta = measure(images) - SIZE / 2
    unit = actions / actions.norm(dim=-1, keepdim=True)
    along = (delta * unit).sum(-1).mean(-1)
    across = (delta * torch.stack((-unit[:, 1], unit[:, 0]), -1)).sum(-1).mean(-1)
    turn = torch.atan2(across, along) / math.radians(8)
    loss = 1 - torch.hypot(along, across) / actions[0].norm()
    return torch.stack((turn, loss), -1)


def network():
    return nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, HORIZON * 2))


def coefficients(net, h):
    x = torch.stack((h[..., 0], 12 * (h[..., 1] - .07)), -1)
    return net(x).unflatten(-1, (HORIZON, 2)) * .1 + h.new_tensor([.93, 0.])


def step(x, v, coeff):
    # 速度更新分解为沿原速度、垂直于原速度的两部分，两个系数均由预测器给出。
    u, w = v.unbind(-1)
    a, b = coeff.unbind(-1)
    v = torch.stack((a * u - b * w, b * u + a * w), -1)
    free = x + v
    wall = free.clamp(RADIUS, SIZE - RADIUS)
    hit = free != wall
    return 2 * wall - free, torch.where(hit, -v, v), hit


def imagine(net, x, v, h, pushes):
    path = []
    for k, c in enumerate(coefficients(net, h).unbind(-2)):
        x, v, _ = step(x, v + pushes[..., k, :], c)
        path.append(x)
    return torch.stack(path, -2)


def train():
    """只比较预测与实拍的未来图像特征。球心读数用于提取输入，隐状态标签不进损失。"""
    encoder = load_model()[0].requires_grad_(False)
    actions, panel, speed, future = world.calibration(192, generator(160016))
    images = render(panel)
    features = encoder.encode(images)
    rank, share = dimension(measure(images))
    controls = {}
    for mode in ("none", "spin", "drag"):
        views = render(world.calibration(192, generator(160016), mode)[1])
        controls[mode] = dimension(measure(views))[0]
    h = codes(actions, images)
    target = encoder.encode(render(future))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1616)
        net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    curve = []
    start = torch.full_like(speed, SIZE / 2)
    for i in range(401):
        xy = imagine(net, start, speed, h, torch.zeros_like(future))
        loss = nn.functional.mse_loss(encoder.encode(render(xy)), target)
        if i in (0, 25, 100, 200, 400):
            curve.append([i, loss.item()])
        if i == 400:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("特征训练未收敛")
    meta = dict(rank=rank, share=share, featureRank=dimension(features)[0], controls=controls, losses=curve)
    torch.save(dict(net=net.state_dict(), meta=meta), WEIGHTS)
    learned.cache_clear()
    print(meta)


@lru_cache(maxsize=1)
def learned():
    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        net = network()
    net.load_state_dict(saved["net"])
    return net.eval().requires_grad_(False), saved["meta"]


def kernel(grid, width, reset):
    # 相邻值更可能，保留少量概率给突变。行表示先前状态。
    p = torch.softmax(-.5 * ((grid[:, None] - grid) / width).square(), -1)
    return (1 - reset) * p + reset / len(grid)


def marginal(grid, p):
    acc = p.cumsum(-1)
    return torch.stack((p @ grid, grid[(acc < .1).sum(-1)], grid[(acc < .9).sum(-1)]), -1)


@torch.no_grad()
def track(net, past, observed, pushes):
    """时间 t 的信念只接收起跑画面、截至 t 的观测和已执行动作。"""
    pos, velocity = state(past)
    grid = torch.stack(torch.meshgrid(SPIN, DRAG, indexing="ij"), -1)
    coeff = coefficients(net, grid)[..., 0, :]
    weights = torch.full((len(pos), len(SPIN), len(DRAG)), 1. / (len(SPIN) * len(DRAG)))
    spin_k = kernel(SPIN, .073, .075)
    drag_k = kernel(DRAG, .004, .04)
    spins, drags, velocities = [], [], []
    for k in range(observed.shape[1] + 1):
        if k:
            reading = measure(observed[:, k - 1])
            v = velocity + pushes[:, k - 1]
            prior = spin_k.T @ weights @ drag_k
            # 推球和已发生的碰撞可能改变自旋。放宽先验，不提前获知变化方向。
            disturbed = bounced | (pushes[:, k - 1].norm(dim=-1) > 0)
            spread = prior.mean(1, keepdim=True)
            prior = torch.where(disturbed[:, None, None], .35 * prior + .65 * spread, prior)
            expected, post, hit = step(pos[:, None, None], v[:, None, None], coeff)
            distance = (expected - reading[:, None, None]).square().sum(-1)
            noise = torch.where(bounced, .095, .036)
            logits = prior.log() - distance / (2 * noise[:, None, None].square())
            weights = logits.flatten(1).softmax(1).view_as(weights)
            bounced = (weights * hit.any(-1)).sum((1, 2)) > .5
            # 穿墙反射时，观测位移与反弹后的速度方向可不同。
            reflected = (post * weights[..., None]).sum((1, 2))
            velocity = torch.where(bounced[:, None], reflected, reading - pos)
            pos = reading
        else:
            bounced = torch.zeros(len(pos), dtype=torch.bool)
        spins.append(marginal(SPIN, weights.sum(2)))
        drags.append(marginal(DRAG, weights.sum(1)))
        velocities.append(velocity)
    return torch.stack(spins, 1), torch.stack(drags, 1), torch.stack(velocities, 1)


@torch.no_grad()
def predict(net, past, observed, pushes):
    spins, drags, v = track(net, past, observed, pushes[:, 1:])
    starts = len(pushes[0]) - HORIZON
    pos = torch.cat((state(past)[0][:, None], measure(observed)), 1)
    h = torch.stack((spins[:, :starts, 0], drags[:, :starts, 0]), -1)
    fixed = h[:, torch.arange(starts).clamp_max(4)]
    single = torch.stack((h[..., 0], torch.full_like(h[..., 1], .07)), -1)
    actions = pushes[:, 1:].unfold(1, HORIZON, 1).transpose(-2, -1)
    paths = {name: imagine(net, pos[:, :starts], v[:, :starts], code, actions)
             for name, code in zip(METHODS, (h, fixed, single))}
    return spins, drags, paths


def evaluate(scene):
    net, _ = learned()
    past = render(history(scene["path"][:, 0], scene["velocity"]))
    spins, drags, paths = predict(net, past, render(scene["path"][:, 1:]), scene["push"])
    answer = scene["path"][:, HORIZON:]
    errors = {k: (v[:, :, -1] - answer).norm(dim=-1) for k, v in paths.items()}
    return spins, drags, paths, errors


def exam(seed):
    scene = world.scenes(TEST, generator(1600000 + seed))
    spins, drags, _, errors = evaluate(scene)
    report = dict(n=TEST, windows=errors["online"].numel(), **learned()[1],
                  errors={k: v.mean().item() for k, v in errors.items()},
                  wins=(errors["online"] < errors["fixed"]).float().mean().item())
    for name, dist in (("spin", spins), ("drag", drags)):
        truth = scene[name][:, 1:]
        mean, low, high = dist[:, 1:].unbind(-1)
        report["mae" + name.title()] = (mean - truth).abs().mean().item()
        report["coverage" + name.title()] = ((low <= truth) & (truth <= high)).float().mean().item()
    return report


def run_experiment(seed):
    torch.set_num_threads(2)
    scene = world.scenes(1, generator(seed))
    spins, drags, paths, errors = evaluate(scene)
    reverse, change = int(scene["reverse"][0]), int(scene["change"][0])
    events = [dict(t=reverse, label="自旋反向"), dict(t=change, label="阻力改变")]
    for t in range(1, world.STEPS + 1):
        if scene["push"][0, t].any():
            events.append(dict(t=t, label="推球"))
        if scene["hit"][0, t]:
            events.append(dict(t=t, label="碰墙"))

    def series(name, dist):
        return dict(truth=numbers(scene[name][0]), mean=numbers(dist[0, :, 0]),
                    low=numbers(dist[0, :, 1]), high=numbers(dist[0, :, 2]))

    forecasts = [dict(**{name: numbers(val[0, t]) for name, val in paths.items()},
                      error={name: val[0, t].item() for name, val in errors.items()})
                 for t in range(world.STEPS + 1 - HORIZON)]
    return dict(seed=seed, horizon=HORIZON, frames=world.STEPS + 1, size=SIZE, radius=RADIUS,
                path=numbers(scene["path"][0]), push=numbers(scene["push"][0]),
                spin=series("spin", spins), drag=series("drag", drags),
                events=sorted(events, key=lambda x: x["t"]), reverse=reverse, change=change,
                forecasts=forecasts, exam=exam(seed))


if __name__ == "__main__":
    train()
    data = run_experiment(73)
    (RUNS / "lesson16.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(data["exam"])
