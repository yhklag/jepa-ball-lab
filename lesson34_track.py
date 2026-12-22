"""第三十四课。用校准与追球的联合似然跟踪偏移。速度、位置和接线都是隐变量。"""
import math

import torch

from lesson28_world import DESIGNS, FRAMES, RADIUS, SITES
from lesson29 import model
from lesson31_wiring import SHIFT, X
from lesson32_world import membership
from lesson33_memory import codes, recent


def likelihoods(data, cal, grid):
    """对每个候选偏移计算校准似然及三次追球的前缀似然，后者保持甲、乙分开。"""
    device = grid.device
    bits, hit, design = data["bits"], data["hit"], data["design"]
    light = torch.special.ndtr((RADIUS-(X-grid).abs())/.36).clamp(1e-6, 1-1e-6)
    shared = membership(device)[:, 4:]
    p = light[:, None].expand(-1, 3)
    linked = torch.nn.functional.pad(shared, (1, 0), value=True)
    chance = torch.where(linked[:, :, None], p, .5)
    digit = (torch.arange(8, device=device)[:, None] & grid.new_tensor([4, 2, 1], dtype=torch.long)).bool()
    rate = torch.where(digit[:, None, None, None], chance, 1-chance).prod(-1)
    lamp = rate[codes(bits), torch.arange(len(bits), device=device)[:, None] % 3]
    # 只取三次已购设计对应的预测球心。
    d, t, r = DESIGNS.to(device)[design].unbind(-1)
    frame = grid.new_tensor(FRAMES, dtype=torch.long)[t]-32
    time = torch.arange(len(bits), device=device)[:, None, None]
    rig = torch.arange(bits.size(1), device=device)[:, None]
    xy = data["paths"][time, rig, :, d, frame] - grid.new_tensor(SITES)[r][..., None, :]
    offset = torch.stack([grid, grid*0], 1)
    distance = (xy[..., None, :]-offset).norm(dim=-1)
    curve = model(cal, device)(RADIUS-distance, t[..., None, None]).sigmoid().clamp(.001, .999)
    chase = torch.where(hit[..., None, None], curve, 1-curve).cumprod(2)
    return lamp, chase


def filter_path(lamp, chase, grid, speeds):
    """两个对照只改变速度集合。先保存读前预测，再用当前观测修正下一轮状态。"""
    n = lamp.size(1)
    source = torch.arange(len(grid), device=grid.device)-speeds[:, None]
    valid = (source >= 0) & (source < len(grid))
    index = source.clamp(0, len(grid)-1)[None, None].expand(n, 3, -1, -1)
    prior = grid.new_full(index.shape, 1/index[0].numel())
    records = []
    for lights, probes in zip(lamp, chase):
        position = prior.sum((1, 2))
        velocity = prior.sum((1, 3))
        after = prior * lights[:, :, None, :]
        joint = .5*(after.sum((1, 2))[:, None, None] * probes).sum(-1)
        prob = joint[:, -1].sum(1)
        records.append(dict(estimate=(position*grid).sum(1),
                            velocity=(velocity*speeds).sum(1)*(grid[1]-grid[0]),
                            joint=prob, post=joint[..., 1]/joint.sum(-1)))
        posterior = after * probes[:, -1].mean(1)[:, None, None] / prob[:, None, None, None]
        # 越过边界的质量和 8% 的重置质量均匀分给全部状态，保留换线的可能。
        advanced = .92*posterior.gather(-1, index)*valid
        prior = advanced + (1-advanced.sum((1, 2, 3), keepdim=True))/prior[0].numel()
    return {k: torch.stack([r[k] for r in records]) for k in records[0]}


def track(data, cal, base, challenge):
    grid = torch.linspace(-SHIFT, SHIFT, 21, device=base.device)
    lamp, chase = likelihoods(data, cal, grid)
    still, moving = [filter_path(lamp, chase, grid, grid.new_tensor(v, dtype=torch.long))
                     for v in ([0], [-2, -1, 1, 2])]
    scores = recent(torch.stack([base, challenge, still["joint"], moving["joint"]], -1).log(), 6)
    ready = (torch.arange(len(base), device=base.device)[:, None] >= 5)
    votes = scores[..., 1:] - scores[..., :1]
    alarms = (votes >= math.log(4)) & ready[..., None]
    old, fixed, drift = alarms.unbind(-1)
    # 下一轮才可使用本轮的证据。静止假设仅用于事后对照。
    select = drift & (votes[..., 2] > votes[..., 0])
    return dict(estimate=moving["estimate"], velocity=moving["velocity"],
                stationary=still["estimate"], oldAlarm=old, stillAlarm=old | fixed,
                alarm=old | drift, driftAlarm=drift, select=select,
                moving=moving["joint"], trendPost=moving["post"],
                oldScore=votes[..., 0], score=votes[..., [0, 2]].amax(-1))
