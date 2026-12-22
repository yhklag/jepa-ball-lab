"""第三十二课。每个周期先对照三扇门，再在同一控制器偏移下追球。"""
import torch

from lesson3 import generator
from lesson28 import gain
from lesson28_world import DESIGNS, RADIUS, SITES, scenes
from lesson29 import predictions
from lesson29_world import OFFSETS
from lesson31_wiring import LABELS, PAIRS, X

ROUNDS = 96
FAULTS = ("正常", "误触发", "漏检")
STATES = len(LABELS) * len(FAULTS)


def schedule(n, seed):
    """每台有三个互不相同的接线与故障组合。快慢顺序、片段长度和回访顺序都随机。"""
    rng = generator(32000000 + seed)
    wires = torch.rand(n, len(LABELS), generator=rng).argsort(1)[:, :3]
    faults = torch.rand(n, 3, generator=rng).argsort(1)
    library = 3 * wires + faults
    slow_first = torch.rand(n, generator=rng) < .5
    fast = (torch.arange(ROUNDS)[:, None] < ROUNDS//2) != slow_first
    actual = torch.empty(ROUNDS, n, dtype=torch.long)
    for i in range(n):
        current, end = 0, 0
        for t in range(ROUNDS):
            if t == end:
                if t:
                    current = (current + int(torch.randint(1, 3, (), generator=rng))) % 3
                span = (5, 11) if fast[t, i] else (17, 26)
                end = t + int(torch.randint(*span, (), generator=rng))
                # 穿过中点的片段仍按抽取该段长度时的速度计分。
                fast[t:end, i] = fast[t, i].item()
            actual[t, i] = library[i, current]
    return actual, fast


def membership(device):
    return torch.tensor([[[a in tag, b in tag] for tag in LABELS]
                         for a, b in PAIRS], device=device)


def calibrate(actual, rng):
    device = actual.device
    time = torch.arange(len(actual), device=device)[:, None]
    linked = membership(device)[time % 3, actual // 3]
    # 同源门共享主门的左右偏移，其余控制器独立。副门无间歇翻转。
    shape = (*actual.shape, 3)
    side = torch.randint(2, shape, generator=rng).to(device)
    side[..., 1:] = torch.where(linked, side[..., :1], side[..., 1:])
    dx = torch.tensor([OFFSETS[0][0], OFFSETS[2][0]], device=device)
    bits = (X - dx[side]).abs() + .36*torch.randn(shape, generator=rng).to(device) <= RADIUS
    flip = torch.rand(actual.shape, generator=rng).to(device) < .4
    bits[..., 0] |= (actual % 3 == 1) & flip
    bits[..., 0] &= ~((actual % 3 == 2) & flip)
    return bits, side[..., 0]


def proposals(visible, cal):
    paths, rates = predictions(visible, cal)
    n = len(paths)
    # 方向各保留一个设计。筛选时对两种偏移均匀平均，不使用任何实际设备读数。
    shifted = rates[:, :, [4, 6]]
    rows = shifted.transpose(1, 2).reshape(2*n, 2, -1)
    score = gain(rows, rates.new_full((2*n,), .5)).view(n, 2, 8, -1).mean(1)
    choice = score.argmax(-1) + score.size(-1) * torch.arange(8, device=rates.device)
    p = shifted.gather(-1, choice[:, None, None].expand(n, 2, 2, -1))
    fp, fn = cal["flips"]
    table = torch.cat([p, p + (1-p)*fp, p*(1-fn)], 2)
    return dict(paths=paths, design=choice, table=table)


@torch.no_grad()
def prepare(base, n, seed, device, cal):
    actual, fast = (v.to(device) for v in schedule(n, seed))
    rng = generator(32100000 + seed)
    bits, side = calibrate(actual, rng)
    truth = torch.randint(2, actual.shape, generator=rng).to(device)
    shifts = torch.tensor([OFFSETS[0], OFFSETS[2]], device=device)[side.flatten()]
    parts, lights = [], []
    for j, start in enumerate(range(0, actual.numel(), 256)):
        m = min(256, actual.numel()-start)
        sl = slice(start, start+m)
        visible, exam = scenes(base, m, seed*100+j, device)
        c = proposals(visible, cal)
        row = torch.arange(m, device=device)[:, None]
        idx = c["design"]
        point = exam["physical"][row, truth.flatten()[sl, None], idx]
        site = torch.tensor(SITES, device=device)[DESIGNS.to(device)[idx, 2]]
        distance = (point-site-shifts[sl, None]).norm(dim=-1)
        lights.append(distance + exam["jitter"][:, 0].gather(1, idx) <= RADIUS)
        parts.append(c)
    hit = torch.cat(lights).view(ROUNDS, n, 8)
    flip = torch.rand(hit.shape, generator=rng).to(device) < .4
    hit |= (actual % 3 == 1)[..., None] & flip
    hit &= ~((actual % 3 == 2)[..., None] & flip)
    data = {k: torch.cat([c[k] for c in parts]).unflatten(0, actual.shape) for k in parts[0]}
    data["bits"] = bits
    return data, dict(actual=actual, fast=fast, truth=truth, hit=hit, side=side)
