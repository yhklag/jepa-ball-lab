"""第三十四课。十二种环境轮换，中段集中回访四种，末段检验其余经验还在不在。"""
import torch

from lesson3 import generator
from lesson28_world import DESIGNS, RADIUS, SITES, scenes
from lesson31_wiring import LABELS, PAIRS, SHIFT, X
from lesson32_world import membership
from lesson33_world import KINDS, describe as previous_description, probes, readings

ROUNDS = 576


def schedule(n, seed):
    rng = generator(34000000 + seed)
    known = torch.rand(n, 21, generator=rng).argsort(1)[:, :3]
    # 反向、漂移、复合各有 BC、BD、CD 三种接线。漂移方向、故障率重逢时不变。
    shared = torch.arange(4, 7).expand(n, 3)
    setup = torch.cat([known, 3*shared, 3*shared, 3*shared], 1)
    signs = 1-2*torch.randint(2, (n, 3), generator=rng)
    signs[:, 1] = -signs[:, 0]
    signs = signs.gather(1, torch.rand(n, 3, generator=rng).argsort(1))
    rates = .65 + .2*torch.rand(2, n, 3, generator=rng)

    # 首末各一遍全排列。中间随机选四种，分三次以不同顺序回访，边界不连抽同一种。
    order = [torch.rand(n, 12, generator=rng).argsort(1)]
    hot = torch.rand(n, 12, generator=rng).argsort(1)[:, :4]
    for length in (4, 4, 4, 12):
        ids = torch.rand(n, length, generator=rng).argsort(1)
        block = hot.gather(1, ids) if length == 4 else ids
        repeat = order[-1][:, -1] == block[:, 0]
        block[repeat] = block[repeat].roll(1, 1)
        order.append(block)
    # 每阶段独立打乱六对互补时长，恰好各 192 周期。
    span = torch.randint(12, 21, (n, 3, 6), generator=rng)
    lengths = torch.cat([span, 32-span], 2)
    lengths = lengths.gather(2, torch.rand(n, 3, 12, generator=rng).argsort(2)).flatten(1)
    ends = lengths.cumsum(1)
    time = torch.arange(ROUNDS)[:, None]
    segment = (time[..., None] >= ends).sum(-1)
    row = torch.arange(n)
    env = torch.cat(order, 1)[row, segment]
    kind, variant = env // 3, env % 3
    state = setup[row, env]
    duration = lengths[row, segment]
    age = time - ends[row, segment] + duration
    direction = signs[row, variant] * (kind == 2)
    drift = SHIFT*direction*(2*age/(duration-1)-1)
    fp, fn = rates[:, row, variant]
    # 首阶段恰好遍历全部环境，之后每段都是回访。
    return dict(env=env, kind=kind, state=state, direction=direction, age=age,
                returning=segment >= 12, dx=drift,
                fp=torch.where(kind == 3, fp, .4*(state%3 == 1)),
                fn=torch.where(kind == 3, fn, .4*(state%3 == 2)))


def calibrate(tape, rng):
    env = tape["env"]
    device = env.device
    pair = torch.arange(len(env), device=device)[:, None] % len(PAIRS)
    linked = membership(device)[pair, tape["state"]//3]
    dx = SHIFT*(1-2*torch.randint(2, (*env.shape, 3), generator=rng).to(device).float())
    main = torch.where(tape["kind"] == 2, tape["dx"], dx[..., 0])
    tape["dx"] = main
    dx[..., 0] = main
    # 反向时仅选中的两扇副门反向联动，剩余副门的偏移独立。
    follow = torch.where(tape["kind"] == 1, -main, main)
    dx[..., 1:] = torch.where(linked, follow[..., None], dx[..., 1:])
    bits = (X-dx).abs() + .36*torch.randn(dx.shape, generator=rng).to(device) <= RADIUS
    bits[..., :1] = readings(bits[..., :1], tape, rng)
    return bits


@torch.no_grad()
def prepare(base, n, seed, device, cal):
    tape = {k: v.to(device) for k, v in schedule(n, seed).items()}
    rng = generator(34100000 + seed)
    bits = calibrate(tape, rng)
    truth = torch.randint(2, (ROUNDS, n), generator=rng).to(device)
    parts, lights = [], []
    designs = DESIGNS.to(device)
    sites = torch.tensor(SITES, device=device)
    for j, start in enumerate(range(0, truth.numel(), 256)):
        m = min(256, truth.numel()-start)
        sl = slice(start, start+m)
        visible, exam = scenes(base, m, seed*1000+j, device)
        c = probes(visible, cal)
        idx = c["design"]
        row = torch.arange(m, device=device)[:, None]
        point = exam["physical"][row, truth.flatten()[sl, None], idx]
        site = sites[designs[idx, 2]]
        shift = tape["dx"].flatten()[sl]
        offset = torch.stack([shift, torch.zeros_like(shift)], 1)
        distance = (point-site-offset[:, None]).norm(dim=-1)
        lights.append(distance + exam["jitter"][:, 0].gather(1, idx) <= RADIUS)
        parts.append(c)
    data = {k: torch.cat([p[k] for p in parts]).unflatten(0, truth.shape) for k in parts[0]}
    data["bits"] = bits
    data["hit"] = readings(torch.cat(lights).view_as(bits), tape, rng)
    tape["truth"] = truth
    return data, tape


def describe(tape, t, i):
    if int(tape["kind"][t, i]) == 1:
        wire = LABELS[int(tape["state"][t, i])//3]
        return f"{wire} 与主门反向联动，另一副门独立"
    return previous_description(tape, t, i)
