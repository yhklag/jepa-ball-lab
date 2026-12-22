"""第二十课。四个预测器只读取连续图像特征、图像位移和发出的动作。"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS, numbers
from lesson4 import frozen_encoder
from lesson20_world import STEPS, scenes
from model import DIM
from physics import RADIUS, SIZE, render

NAMES = ["无记忆", "短期记忆", "GRU", "Transformer"]
INPUT = DIM + 6
WINDOW = 4
WEIGHTS = RUNS / "lesson20.pt"


@torch.no_grad()
def camera(encoder, xy):
    """只从每帧灰度图读取冻结的 JEPA 表征与亮度质心。"""
    grid = torch.arange(SIZE, device=xy.device) + .5
    features, centers = [], []
    for block in xy.split(256):
        images = render(block)
        features.append(encoder.encode(images))
        mass = images.sum((-2, -1))
        centers.append(torch.stack((images.sum(-2) @ grid, images.sum(-1) @ grid), -1) / mass[..., None])
    return torch.cat(features), torch.cat(centers)


def tokens(z, center, actions):
    # 最后一张观测只作目标。每条输入具有相同的局部运动读数，无需提供模拟器速度。
    pos = center[:, :actions.size(1)]
    motion = pos.diff(dim=1, prepend=pos[:, :1])
    return torch.cat([z[:, :actions.size(1)], pos / 8 - 2, motion, actions], -1)


class MemoryNet(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index
        if index < 2:
            width = (184, 160)[index]
            self.body = nn.Sequential(nn.Linear(INPUT * (1 if index == 0 else WINDOW), width),
                                      nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        elif index == 2:
            width = 100
            self.body = nn.GRU(INPUT, width, batch_first=True)
        else:
            width = 48
            self.embed = nn.Linear(INPUT, width)
            self.position = nn.Parameter(torch.randn(1, STEPS, width) * .12)
            self.body = nn.ModuleList([nn.TransformerEncoderLayer(
                width, 4, 96, dropout=0., activation="gelu", batch_first=True, norm_first=True)
                for _ in range(2)])
            self.register_buffer("mask", torch.ones(STEPS, STEPS, dtype=torch.bool).triu(1))
        self.head = nn.Linear(width, DIM + 2)

    def forward(self, x):
        if self.index == 0:
            h = self.body(x)
        elif self.index == 1:
            windows = F.pad(x, (0, 0, WINDOW - 1, 0)).unfold(1, WINDOW, 1)
            h = self.body(windows.flatten(2))
        elif self.index == 2:
            h, _ = self.body(x)
        else:
            t = x.size(1)
            h = self.embed(x) + self.position[:, :t]
            for layer in self.body:
                h = layer(h, src_mask=self.mask[:t, :t])
        # 四组共用相同的残差基线。前八维预测特征变化，末两维预测图像位移。
        out = self.head(h)
        return out[..., :DIM], out[..., DIM:] + x[..., -4:-2]


@torch.no_grad()
def replay(seed, report, states):
    encoder, _ = frozen_encoder()
    nets = [MemoryNet(i) for i in range(len(NAMES))]
    for model, weights in zip(nets, states, strict=True):
        model.load_state_dict(weights)
        model.eval()
    pairs = []
    for lag in (5, 8):
        xy, actions = scenes(1, seed, pair_delay=lag)
        z, pos = camera(encoder, xy[:, :-1])
        x = tokens(z, pos, actions)
        pred = torch.stack([pos[:, -1] + net(x)[1][:, -1] for net in nets])
        pairs.append(dict(delay=lag, issued=STEPS - 1 - lag, paths=numbers(xy), actions=numbers(actions),
                          pred=numbers(pred), gap=float((xy[0, -1] - xy[1, -1]).norm())))
    return dict(seed=seed, size=SIZE, radius=RADIUS, models=NAMES, pairs=pairs, exam=report)


def run_experiment(seed):
    torch.set_num_threads(2)
    saved = json.loads((RUNS / "lesson20.json").read_text("utf8"))
    return replay(seed, saved["exam"], torch.load(WEIGHTS, map_location="cpu", weights_only=True))
