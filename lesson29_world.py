"""第二十九课出题端。四扇门的潜在读数预先生成，付费前控制器看不到。"""
import torch

from lesson3 import generator
from lesson28_world import DESIGNS, RADIUS, SITES

GATES = ("主门", "同源门", "独立门 1", "独立门 2")
FAULTS = ("正常", "误触发", "漏检", "坐标偏移", "延迟", "共同故障")
OFFSETS = ((2.25, 0.), (0., 2.25), (-2.25, 0.), (0., -2.25))


def equipment(n, rng):
    # 共同故障绑定主门和同源门的坐标控制器。其余故障独立抽，同一局不重抽。
    weights = torch.tensor([60., 8., 8., 8., 8.])
    state = torch.multinomial(weights, n * 4, replacement=True, generator=rng).view(n, 4)
    shared = torch.rand(n, generator=rng) < .08
    state[shared, :2] = 5
    # 两扇独立门具有相同的边际偏移概率，但不和主门共用任何硬件。
    state[:, 2:][torch.rand(n, 2, generator=rng) < .08] = 3
    direction = torch.randint(4, (n, 4), generator=rng)
    direction[shared, 1] = direction[shared, 0]
    return state, direction


def offsets(state, direction):
    displaced = (state == 3) | (state == 5)
    return torch.tensor(OFFSETS, device=state.device)[direction] * displaced[..., None]


def readings(exam, seed, clean=False, showcase=False):
    """同一开场的两种真相复用仪器与噪声。历史对照保留原始主门比特。"""
    n, _, size = exam["hit"].shape
    device = exam["hit"].device
    rng = generator(29000000 + seed)
    state, direction = equipment(n, rng)
    if clean:
        state.zero_()
    if showcase:
        # 每类都提供可回放的例子，展示局不参加统计。
        state[:, 0] = torch.arange(n) % 6
        shared = state[:, 0] == 5
        state[:, 1] = torch.where(shared, 5, 0)
        direction[shared, 1] = direction[shared, 0]
    state, direction = state.to(device), direction.to(device)
    shift = offsets(state, direction)
    sites = shift.new_tensor(SITES)[DESIGNS[:, 2]]
    center = sites + shift[:, :, None]
    points = torch.where((state == 4)[:, None, :, None, None],
                         exam["earlier"][:, :, None], exam["physical"][:, :, None])
    distance = (points - center[:, None]).norm(dim=-1)
    jitter = .36 * torch.randn(n, 1, 4, size, generator=rng).to(device)
    jitter[:, :, 0] = exam["jitter"]
    hit = distance + jitter <= RADIUS
    flip = torch.rand(n, 1, 4, size, generator=rng).to(device) < .40
    hit |= (state == 1)[:, None, :, None] & flip
    hit &= ~((state == 2)[:, None, :, None] & flip)
    return dict(hit=hit, state=state, shift=shift)


def bench(seed, device):
    """独立标定集。用检修标签统计故障构成，用强制熄灯和亮灯的测试估计翻转率。"""
    rng = generator(29100000 + seed)
    state, _ = equipment(4096, rng)
    primary = state[:, 0].to(device)
    counts = torch.bincount(primary, minlength=len(FAULTS)).float()
    # 坐标偏移和共同偏移对主门有相同响应，单凭主门无法拆分。
    priors = torch.cat([counts[:3], counts[4:5], ((counts[3] + counts[5]) / 4).repeat(4)])
    test = torch.rand(4096, 16, generator=rng).to(device) < .40
    rates = [test[primary == i].float().mean() for i in (1, 2)]
    return dict(priors=(priors / priors.sum()).tolist(), flips=[float(x) for x in rates])
