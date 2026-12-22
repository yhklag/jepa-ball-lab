"""第二十四课。复位试推、独立的随机延迟和带噪观测。"""
import torch

from lesson3 import generator
from lesson23_world import ACTIONS, physical

LAGS = (0, 3, 5)
BUDGET = 8
THRESHOLD = .95
SENSOR = 3  # 第35帧，路径从第32帧起
EDGE, SIGMA = 1.25, .40
CELLS = ("左上", "上", "右上", "左", "中心", "右", "左下", "下", "右下")


def futures(opening):
    """只在生成训练标签、执行试推或事后评分时使用。"""
    n = len(opening[0])
    rows, actions = torch.cartesian_prod(torch.arange(n), torch.arange(len(ACTIONS))).T
    immediate = physical(opening, 0, rows, actions)[:, :1]
    delayed = physical(opening, 4, rows, actions)
    return torch.cat([immediate, delayed], 1).view(n, len(ACTIONS), len(LAGS), 6, 2)


def draw(env, rounds, rng):
    """0、1、2 分别指 LAGS 中的 0、3、5 帧。每次随机世界都重新抽签。"""
    toss = torch.randint(1, 3, (len(env), rounds), generator=rng)
    return torch.where(env[:, None] == 2, toss, 2 * env[:, None])


def trials(n, seed, device):
    # 同一开场交叉三种真实环境。所有策略共用每个试次的抽签和传感器噪声。
    rng = generator(seed + 24000000)
    env = torch.arange(3).repeat_interleave(n)
    lag = draw(env, BUDGET, rng)
    noise = SIGMA * torch.randn(len(env), BUDGET, 2, generator=rng)
    random = torch.randint(len(ACTIONS), (len(env), BUDGET), generator=rng)
    return tuple(x.to(device) for x in (env, lag, noise, random))


def observe(delta, noise):
    """每个坐标按正负阈值切三段。返回一个格号，绝不返回延迟。"""
    xy = delta + noise
    cell = (xy > EDGE).long() - (xy < -EDGE).long() + 1
    return cell[..., 1] * 3 + cell[..., 0]
