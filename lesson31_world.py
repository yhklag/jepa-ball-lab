"""第三十一课。固定一台主门连续观察不同球场，策略之间复用潜在读数。"""
import torch

from lesson3 import generator
from lesson28 import gain
from lesson28_world import RADIUS, scenes
from lesson29 import predictions
from lesson30 import fixture_rates

ROUNDS = 24
MAX_READS = 5
PRIOR = (.60, .20, .20)
DIRECTIONS = 8


def proposals(visible, cal):
    paths, rates = predictions(visible, cal)
    n = len(paths)
    # 每个推力方向保留一个最能区分两种球路的设计。另有门心、远处两种已知位置。
    info = gain(rates[:, :, 0], paths.new_full((n,), .5))
    by_dir = info.view(n, DIRECTIONS, -1)
    best, pick = by_dir.max(-1)
    pick = pick + by_dir.size(-1) * torch.arange(DIRECTIONS, device=paths.device)
    chase = rates[:, :, :3].gather(-1, pick[:, None, None].expand(n, 2, 3, -1))
    standard = fixture_rates(cal, paths.device)[:3, :2].expand(n, 2, 3, 2)
    table = torch.cat([chase, standard], -1).flatten(1, 2).clamp(1e-6, 1 - 1e-6)
    return dict(table=table, first=best.argmax(1), design=pick, paths=paths)


def prepare(base, n, seed, device, cal, rounds=ROUNDS):
    rng = generator(seed + 31000000)
    fault = torch.multinomial(torch.tensor(PRIOR), n, replacement=True, generator=rng).to(device)
    truth = torch.randint(2, (rounds, n), generator=rng).to(device)
    # 每局选择全新的球路。甲乙真值不进入控制端，上一局的球路也不进入下一局。
    batches, lights = [], []
    for j, start in enumerate(range(0, n * rounds, 256)):
        size = min(n * rounds - start, 256)
        visible, exam = scenes(base, size, seed * 100 + j, device)
        c = proposals(visible, cal)
        sides = truth.flatten()[start:start+size]
        hit = exam["hit"][torch.arange(size, device=device), sides]
        lights.append(hit.gather(1, c["design"]))
        batches.append(c)
    data = {k: torch.cat([b[k] for b in batches]).unflatten(0, (rounds, n)) for k in batches[0]}
    normal = torch.cat(lights).view(rounds, n, DIRECTIONS)
    # 同一夹具可重复校准。按该位置使用次数取独立噪声，避免重读相同的随机结果。
    shape = (rounds, n, 2, MAX_READS)
    distance = torch.tensor([0., 6.]).view(1, 1, 2, 1)
    standard = distance + .36 * torch.randn(shape, generator=rng) <= RADIUS
    bits = torch.cat([normal, standard.flatten(2).to(device)], 2)
    flip = torch.rand(bits.shape, generator=rng).to(device) < .4
    bits |= (fault == 1)[None, :, None] & flip
    bits &= ~((fault == 2)[None, :, None] & flip)
    return data, dict(fault=fault, truth=truth, bits=bits)
