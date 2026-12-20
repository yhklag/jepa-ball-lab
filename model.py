"""教学版 JEPA。网络只接触像素，球心和反弹公式都不在这里。"""

import torch
from torch import nn
from torch.nn import functional as F

from physics import SIZE, CONTEXT, FUTURE

DIM = 8


class BallJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        # 同一个编码器分别处理每张图，不能从时间维偷看后面的帧。
        self.encoder = nn.Sequential(
            nn.AvgPool2d(4, stride=2, padding=1),
            nn.Flatten(),
            nn.Linear((SIZE // 2) ** 2, 96),
            nn.SiLU(),
            nn.Linear(96, DIM),
        )
        # 输入按时间排列的四份特征，一次预测整个未来，推理时不喂真实未来。
        self.predictor = nn.Sequential(
            nn.Linear(CONTEXT * DIM, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, FUTURE * DIM),
        )

    def encode(self, frames):
        return self.encoder(frames.reshape(-1, 1, SIZE, SIZE)).reshape(*frames.shape[:-2], DIM)

    def forecast(self, history):
        return self.predictor(history.flatten(1)).reshape(-1, FUTURE, DIM)

    def forward(self, observed):
        return self.forecast(self.encode(observed))


def objective(model, frames, regularize):
    """只有特征误差能让两边一起缩到常数。正常组另加方差与去相关约束。"""
    z = model.encode(frames)
    predicted = model.forecast(z[:, :CONTEXT])
    error = F.mse_loss(predicted, z[:, CONTEXT:])
    if not regularize:
        return error

    # 各维要能区分不同画面，也尽量别让 8 个维度都重复记录同一件事。
    features = z.flatten(0, 1)
    centered = features - features.mean(0)
    cov = centered.T @ centered / (len(centered) - 1)
    spread = F.relu(1 - (cov.diagonal() + 1e-4).sqrt()).mean()
    off_diagonal = cov - torch.diag(cov.diagonal())
    redundancy = off_diagonal.square().sum() / DIM
    return error + 2 * spread + 0.08 * redundancy
