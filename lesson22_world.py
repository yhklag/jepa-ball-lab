"""第二十二课的配对世界。只改一条动作的方向、力度或发出时刻。"""
import torch

from lesson16_world import advance
from lesson21_world import LAST, pushes

LAG = 5
HORIZON = 4
TASKS = ["改方向", "改力度", "等待 2 → 5", "等待 5 → 2", "植入推力"]
# 每个向量依次为方向、力度、已等帧数。0 表示没有这条指令。
LABELS = torch.cat([torch.zeros(1, 3, dtype=torch.long),
                    torch.cartesian_prod(torch.arange(1, 9), torch.arange(1, 4), torch.arange(1, 6))])


def code(d, p, age):
    return 1 + (d - 1) * 15 + (p - 1) * 5 + age - 1


def timing_controls(opening):
    """额外对照。四次试推在两组中产生同一段视频，只改旧指令的时间戳。"""
    path, actions, _ = opening
    applied = actions.roll(LAG, dims=1)
    # 前两步没有推力，初始位置离墙足够远。第二步的位移就是此刻速度。
    x = path[:, 2]
    v = x - path[:, 1]
    frames = list(path[:, :3].unbind(1))
    for t in range(2, LAST):
        x, v, _ = advance(x, v + applied[:, t], torch.zeros(len(v)), torch.full((len(v),), .12))
        frames.append(x)
    video = torch.stack(frames, 1)
    return (video, applied, v), (video, actions, v)


def trials(n):
    """同一批开场交叉八方向、三档力度。各行是开场、原编号、目标编号。"""
    b, d, p = torch.cartesian_prod(torch.arange(n), torch.arange(1, 9), torch.arange(1, 4)).T
    due, later = code(d, p, 5), code(d, p, 2)
    return [(b, due, code((d + 1) % 8 + 1, p, 5)), (b, due, code(d, p % 3 + 1, 5)),
            (b, later, due), (b, due, later), (b, torch.zeros_like(due), due)]


def physical(opening, b, ids):
    """独立按真实动力学推进四帧。只用于事后评分，发令帧加五才产生冲量。"""
    path, _, velocity = opening
    x, v = path[b, -1], velocity[b]
    d, p, age = LABELS[ids].T
    force = pushes((d - 1).clamp_min(0), (p - 1).clamp_min(0))
    issued = LAST - age
    spin = torch.zeros(len(b))
    drag = torch.full_like(spin, .12)
    future = []
    for t in range(LAST, LAST + HORIZON):
        kick = force * ((d > 0) & (issued + LAG == t))[:, None]
        x, v, _ = advance(x, v + kick, spin, drag)
        future.append(x)
    return torch.stack(future, 1)
