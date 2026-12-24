"""第52课。按相对方向分六头，从第16帧的输入直接生成第二推。仅离线拟合可看终局分。"""
from contextlib import closing, nullcontext
from pathlib import Path

import torch

from lesson36_world import limit
from lesson38_opencl import Planner

HEADS = 6
HIDDEN = 128


class Trainer(Planner):
    source = Path(__file__).with_suffix(".cl")

    def product(self, a, b, activate=False):
        rows, width = a.shape
        cols = b.size(1)
        assert width == b.size(0)
        # 复用 Planner 的两通道缓冲区，实际矩阵的宽度和激活开关写在首对。
        header = a.new_tensor([[width, int(activate)]])
        zero = a.new_zeros(1, 2)
        left = torch.nn.functional.pad(a.flatten(), (0, a.numel() % 2)).view(1, -1, 2)
        # Planner 从第 2 维读取列数。内核按原矩阵的行优先顺序访问，不能转置数据。
        result = self(header, zero, zero, left, a.new_zeros(1, rows, 2),
                      b.contiguous().view(1, cols, width), True, channels=1)
        return result.view(rows, cols)


def axes(x):
    # 第一头沿旧指令方向。相反方向的成功动作分到不同头，避免平均后推力抵消。
    theta = torch.atan2(x[:, 1], x[:, 0])[:, None]+torch.arange(HEADS)*(2*torch.pi/HEADS)
    return torch.stack([theta.cos(), theta.sin()], -1)


def teachers(x, y, weights):
    basis = axes(x)
    sector = (y[..., :2] @ basis.transpose(1, 2)).argmax(2)
    scores = weights[:, :, None].masked_fill(sector[:, :, None] != torch.arange(HEADS), -torch.inf)
    best, idx = scores.max(1)
    picked = y[torch.arange(len(x))[:, None], idx]
    a, b = picked[..., :2].unbind(-1)
    c, s = basis.unbind(-1)
    label = torch.stack([a*c+b*s, b*c-a*s, picked[..., 2]/16], -1)
    # 没有候选或没有正回报的扇区权重记零，避免把缺失动作当成零推力示范。
    return label, best.clamp_min(0), picked


def design(x, mean, std, projection, gpu=None):
    z = ((x-mean)/std).clamp(-5, 5)
    z = torch.cat([z, x.new_ones(len(x), 1)], 1)
    h = (z @ projection).tanh() if gpu is None else gpu.product(z, projection, True)
    return torch.cat([z[:, -1:], h], 1)


@torch.no_grad()
def fit(x, y, weights, *, gpu=True):
    """随机隐层固定。用六组加权岭回归学习输出层，保存全部参数以便脱离 GPU 推理。"""
    if (x.ndim != 2 or x.size(1) < 3 or not len(x) or weights.ndim != 2 or not weights.size(1)
            or y.shape != (*weights.shape, 3) or len(x) != len(y) or (weights < 0).any()
            or not all(t.isfinite().all() for t in (x, y, weights))):
        raise ValueError("需要有限的特征、动作与非负终局分")
    x, y, weights = x.float(), y.float(), weights.float()
    labels, w, picked = teachers(x, y, weights)
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(.04)
    gen = torch.Generator().manual_seed(520)
    projection = torch.randn(x.size(1)+1, HIDDEN, generator=gen)
    projection[:-1] /= x.size(1)**.5
    projection[-1] *= .5
    with closing(Trainer()) if gpu else nullcontext() as card:
        phi = design(x, mean, std, projection, card)
        # 同一个矩阵乘法得到六组 Phi.T W Phi 与 Y.T W Phi。
        lhs = torch.cat([phi.T.expand(HEADS, -1, -1), labels.permute(1, 2, 0)], 1)*w.T[:, None]
        lhs = lhs.flatten(0, 1)
        stats = card.product(lhs, phi) if card else lhs @ phi
        device = card.device.split(" · ")[0]+" · OpenCL 隐层与加权矩阵，CPU 解输出层" if card else "CPU"
    stats = stats.unflatten(0, (HEADS, -1)).double()
    gram, rhs = stats[:, :-3], stats[:, -3:].transpose(1, 2)
    ridge = .01*w.sum(0).clamp_min(1)
    gram.diagonal(dim1=1, dim2=2).add_(ridge[:, None])
    readout = torch.linalg.solve(gram, rhs).float()
    model = dict(device=device, samples=len(x), candidates=y.size(1), hidden=HIDDEN, heads=HEADS,
                 mean=mean.tolist(), std=std.tolist(), projection=projection.tolist(), readout=readout.tolist(),
                 counts=(w > 0).sum(0).tolist())
    active = w > 0
    model["mae"] = (((generate(model, x)-picked).abs()*active[..., None]).sum((0, 1))
                    / active.sum().clamp_min(1)).tolist()
    return model


@torch.no_grad()
def generate(model, x):
    """只使用当前可见前缀，输出 [局, 6, (dx, dy, 等待帧)]，等待从第 16 帧起算。"""
    x = x.float()
    mean, std, projection, readout = [x.new_tensor(model[k]) for k in ("mean", "std", "projection", "readout")]
    h = design(x, mean, std, projection)
    a, b, delay = (h @ readout).transpose(0, 1).unbind(-1)
    c, s = axes(x).unbind(-1)
    action = limit(torch.stack([a*c-b*s, a*s+b*c], -1))
    return torch.cat([action, (16*delay).round().clamp(0, 16)[..., None]], -1)
