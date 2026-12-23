"""视觉回放配准。动、静先验各占一半，防止多列运动候选就自动提高动板得分。"""
from functools import lru_cache

import torch

from lesson36 import centers
from lesson40_world import move

THRESHOLD = .70
SAMPLES = 24


@lru_cache(maxsize=4)
def bank(expanded, legacy):
    # 旧题另用其公开的初始位置范围。加入居中的静板，避免自动将中间接触当作移动。
    rows = [[] for _ in range(5)]
    fixed = (81, 81, 0)
    for x in (14, 16, 18):
        if legacy:
            for top, bot in ((4, 15), (5, 15), (16, 27), (17, 27), (9, 20), (11, 21)):
                rows[0].append([x, top, bot, 0, *fixed])
                if top in (9, 11):
                    continue
                sign = 1 if top < 9 else -1
                for v in (.115, .14):
                    rows[2 if sign > 0 else 1].append([x, top, bot, sign*v, *fixed])
                    if expanded:
                        rows[3].append([x, top, bot, sign*2*v, 31, 62, 2])
                        rows[4].append([x, top, bot, sign*v, 22, 48, 1])
        else:
            for top, bot in ((9.6, 21.6), (10., 22.), (10.4, 22.4)):
                rows[0].append([x, top, bot, 0, *fixed])
                for sign in (-1, 1):
                    for v in (.064, .080, .095):
                        rows[1 if sign < 0 else 2].append([x, top, bot, sign*v, *fixed])
                    if expanded:
                        for turn in (18, 20, 22):
                            for v in (.225, .29):
                                rows[3].append([x, top, bot, sign*v, turn, 3*turn, 2])
                        for t in (18, 25):
                            for v in (.09, .12):
                                rows[4].append([x, top, bot, sign*v, t, t+26, 1])
    kinds = torch.tensor([i for i, group in enumerate(rows) for _ in group])
    prior = torch.tensor([(.5 if i == 0 else .5/(4 if expanded else 2))/len(group)
                          for i, group in enumerate(rows) for _ in group])
    return torch.tensor(sum(rows, []), dtype=torch.float32), kinds, prior.log()


def assess(posterior, kinds, defer):
    mass = posterior.new_zeros((len(posterior), 5))
    mass.scatter_add_(1, kinds.expand(len(posterior), -1), posterior)
    moving = mass[:, 1:].sum(1)
    kind = torch.where(moving > .50001, 1+mass[:, 1:].argmax(1), 0)
    if defer:
        kind = torch.where(torch.maximum(moving, mass[:, 0]) >= THRESHOLD, kind, -1)
    return mass, kind


def observe(logw, bank_walls, p, v, action, delay, start, images, visible):
    """只回放本段可见帧，禁止在命中之后取证。误差容忍量以场地格为单位。"""
    xy = centers(images)
    path, _, _ = move(p[:, None], v[:, None], bank_walls[None], start, xy.size(1),
                      action[:, None], delay[:, None])
    # 竖板只改变横向运动。外墙与亚像素测速误差由各候选共同承担。
    delta = (path[..., 0]-xy[:, None, :, 0]).abs()
    seen = torch.arange(xy.size(1)) < visible[:, None]
    residual = delta.masked_fill(~seen[:, None], 0.).amax(-1)
    excess = residual-residual.amin(-1, keepdim=True)
    return logw-((excess-.70).relu()/.40).clamp_max(7.)


def sample(walls, kinds, logw):
    """用后验分位点挑选 24 个代表，保留重复频率。"""
    q = (torch.arange(SAMPLES)+.5)/SAMPLES
    idx = torch.searchsorted(logw.softmax(1).cumsum(1), q.expand(len(logw), -1).contiguous())
    idx.clamp_max_(len(walls)-1)
    return walls[idx], kinds[idx] > 0
