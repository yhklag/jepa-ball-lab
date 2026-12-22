"""第三十七课。四种步长共享同一网络结构，分别只监督终点或监督全部四十八帧。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS
from lesson3 import generator
from lesson5 import history
from lesson36_world import LIMIT, limit
from model import DIM
from physics import CONTEXT, render, rollout

HORIZON = 48
STRIDES = (48, 4, 8, 16)
METHODS = tuple(f"{label} · {kind}" for kind in ("仅终点", "逐帧")
                for label in ("直接", "每 4 帧", "每 8 帧", "每 16 帧"))
MAIN = 6  # 评测前固定使用逐帧组的八帧模型做后续试验
SEEDS = (3701, 3702, 3703)
TRAIN, BATCH, UPDATES = 32768, 192, 1500
WEIGHTS = RUNS / "lesson37.pt"


class Predictor(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.stride = STRIDES[index % 4]
        self.dense = index >= 4
        self.start = nn.Sequential(nn.Linear(CONTEXT*DIM+2, 128), nn.SiLU(), nn.Linear(128, 96))
        self.roll = nn.GRU(2, 96, batch_first=True)
        self.project = nn.Linear(96, 96)
        self.clock = nn.Linear(1, 96, bias=False)
        self.head = nn.Linear(96, DIM)
        # 每段内的相对读出时刻，末点为零。仅终点组只读最后一段的末点。
        phase = torch.arange(1, self.stride+1, dtype=torch.float32)/self.stride-1
        self.register_buffer("phase", phase[:, None], persistent=False)

    def forward(self, past, action, frames=HORIZON):
        if frames % self.stride or not 0 < frames <= HORIZON:
            raise ValueError("需推演整数段，且不超过 48 帧")
        x = torch.cat([past[:, -1], 8*past.diff(dim=1).flatten(1), action], 1)
        # 冲量只进入初态。之后每段重复同一个状态转移，输入不含未来观测。
        empty = x.new_zeros(len(x), frames//self.stride, 2)
        states, _ = self.roll(empty, self.start(x).unsqueeze(0))
        if not self.dense:
            return self.head(F.silu(self.project(states[:, -1:])))
        hidden = self.project(states)[:, :, None]+self.clock(self.phase)
        return self.head(F.silu(hidden)).flatten(1, 2)


@torch.no_grad()
def dataset(encoder, device):
    u = torch.rand(TRAIN, 6, generator=generator(3700001))
    p, v = 6+20*u[:, :2], 2.4*(u[:, 2:4]-.5)
    action = limit(2*LIMIT*(u[:, 4:]-.5))
    xy = torch.cat([history(p, v), rollout(p, v+action, HORIZON+1)[:, 1:]], 1)
    z = torch.cat([encoder.encode(render(block.to(device))) for block in xy.split(256)])
    return z[:, :CONTEXT], action.to(device), z[:, CONTEXT:]


def train(index, seed, data, device):
    torch.manual_seed(seed)
    net = Predictor(index).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    batches = torch.randint(TRAIN, (UPDATES, BATCH), generator=generator(seed+100)).to(device)
    past, action, target = data
    labels = target if net.dense else target[:, -1:]
    curve = []
    for step, idx in enumerate(batches):
        opt.param_groups[0]["lr"] = .002*(.55+.45*math.cos(math.pi*step/UPDATES))
        loss = F.mse_loss(net(past[idx], action[idx]), labels[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if step+1 in (1, 300, 900, UPDATES):
            curve.append(float(loss.detach()))
    assert all(math.isfinite(x) for x in curve)
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}, curve


def train_all(encoder, device):
    data = dataset(encoder, device)
    weights, logs = [], []
    for seed in SEEDS:
        group, curves = [], []
        for i, name in enumerate(METHODS):
            state, curve = train(i, seed, data, device)
            print(seed, name, round(curve[-1], 5), flush=True)
            group.append(state)
            curves.append(curve)
        weights.append(group)
        logs.append(curves)
    return dict(weights=weights, curves=logs)


def restore(state, index, device):
    net = Predictor(index)
    net.load_state_dict(state)
    return net.eval().to(device)
