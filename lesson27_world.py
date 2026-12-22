"""第二十七课的出题端。所有策略共享同一组潜在测量，控制器只能读取已付费的部分。"""
import torch

from lesson3 import generator
from lesson21_world import pushes
from lesson23_world import ACTIONS, openings
from lesson25 import Branches, inputs
from lesson25_world import STEPS, simulate

SOURCES = ("JEPA", "相机 A", "相机 B", "运动计")
LABELS = ("正常", "偏移", "噪声", "延迟", "失效")
PROBES = ("读固定标记", "读运动计", "开相机 B", "反向重推")
COSTS = (1, 2, 3, 3)
NAMES = ("并发故障", "盲区 · 模型偏移", "盲区 · 相机偏移", "恢复参照", "随机现场")


@torch.no_grad()
def scenes(enc, net, model, n, seed, device, twins=False, demo=False):
    """同局故障贯穿两次推力。模型接收历史画面，不会看到无污染的未来。"""
    rng = generator(seed + 27000000)
    film, speed, _, _ = openings(n, seed)
    film, speed = film.to(device), speed.to(device)
    action = 3 * torch.randint(8, (n,), generator=rng) + 1
    reverse = ((action // 3 + 4) % 8) * 3 + 2
    actions = torch.stack([action, reverse], 1).to(device)
    forces = pushes(*ACTIONS.T).to(device)
    bank = Branches(model, *inputs(enc, net, film))
    idx = torch.arange(n, device=device)
    predicted = bank.paths[idx[:, None], 3, actions]
    actual = simulate(film[:, -1, None], speed[:, None], forces[actions],
                      torch.full_like(actions, 3))
    labels = torch.randint(1, 5, (n, 4), generator=rng)
    labels[torch.rand(n, 4, generator=rng) < .54] = 0
    angle = 2 * torch.pi * torch.rand(n, 4, generator=rng)
    bias = torch.stack([angle.cos(), angle.sin()], -1)
    bias *= 1.15 + torch.rand(n, 4, 1, generator=rng)
    delay = torch.randint(1, 4, (n, 4), generator=rng)
    noise = torch.randn(n, 2, 4, STEPS, 2, generator=rng)
    marker_noise = torch.randn(n, 8, 2, generator=rng)
    marker_ok = torch.rand(n, generator=rng) > .12
    # 成对试题让 M 和 A 在两边共同平移，所有无锚相对观测逐位相同。
    # 演示只配平第 2 至 4 个案例，其余案例使用各自的开场和测量。
    if twins or demo:
        if twins:
            pairs = torch.arange(0, n, 2)
        else:
            pairs = torch.tensor([1])
            labels[0] = torch.tensor([1, 2, 0, 3])
            marker_ok[0] = True
        for x in (predicted, actual, actions, noise, marker_noise):
            x[pairs + 1] = x[pairs]
        labels[pairs] = torch.tensor([1, 0, 0, 0])
        labels[pairs + 1] = torch.tensor([0, 1, 0, 0])
        bias[pairs, 0] = torch.tensor([1.5, 0.])
        bias[pairs + 1, 1] = torch.tensor([-1.5, 0.])
        marker_ok[pairs] = marker_ok[pairs + 1] = True
        if demo:
            for x in (predicted, actual, actions, noise, marker_noise, labels, bias):
                x[3] = x[1]
            marker_ok[3] = True
            labels[1:3, 2] = 4
            marker_ok[1:3] = False
    labels = labels.to(device)
    displacement = actual - actual[:, :, :1]
    full = torch.stack([predicted, actual, actual, displacement], 2)
    t = torch.arange(STEPS, device=device)
    # 失去同步的设备读取更早的帧，最早处保持第一帧。
    times = (t - delay.to(device)[:, :, None] * (labels == 3)[:, :, None]).clamp_min(0)
    full = full.gather(3, times[:, None, :, :, None].expand_as(full))
    offset = bias.to(device) * (labels == 1)[..., None]
    drift = offset[:, None, :, None].expand_as(full).clone()
    drift[:, :, 3] *= (t / (STEPS - 1))[:, None]
    std = torch.tensor([.04, .16, .16, .09], device=device)[None].expand(n, -1)
    std = torch.where(labels == 2, .72, std)
    readings = full + drift + noise.to(device) * std[:, None, :, None, None]
    # 量化到 1/128 像素，使平移反例不会被浮点舍入的细微差异泄题。
    readings = (readings * 128).round() / 128
    if twins or demo:
        readings[pairs + 1, :, :2] = readings[pairs, :, :2] - readings.new_tensor([1.5, 0.])
    alive = labels != 4
    readings = readings * alive[:, None, :, None, None]
    # 标记在 A 的同一画面坐标系内，分享其偏移与噪声，读数取 8 个样本的平均。
    marker = 6 + offset[:, 1] + marker_noise.to(device).mean(1) * std[:, 1, None]
    ok = marker_ok.to(device) & alive[:, 1]
    return dict(paths=readings[:, 0], reverse=readings[:, 1, :2], alive=alive,
                marker=marker, ok=ok, actions=actions, actual=actual, truth=labels)
