"""第三十六课的裁判。画面、策略输入与出题状态分开，球心连续三帧进圈才得分。"""
import torch

from lesson3 import generator
from lesson5_world import TARGET_RADIUS
from lesson6 import step
from physics import SIZE

WORLDS = ("熟悉场地", "边缘目标", "陌生阻力", "陌生重力", "陌生挡板", "左右互换")
INTERVAL, TURNS, HOLD = 16, 3, 3
LIMIT = 1.4


def limit(action):
    return action / (action.norm(dim=-1, keepdim=True) / LIMIT).clamp_min(1)


def scene(n, seed, world):
    """三种陌生物理变化在第一推后生效。左右题的开场逐帧一致，只换目标图。"""
    rng = generator(36000000 + seed)
    u = torch.rand(n, 8, generator=rng)
    p = 9 + 14*u[:, :2]
    v = 1.4*(u[:, 2:4]-.5)
    goal = 7 + 18*u[:, 4:6]
    if world == 1:
        # 一个坐标落在训练目标范围 [7,25] 外，另一个仍可自由变化。
        edge = 3 + 2*u[:, 6]
        goal[:, 0] = torch.where(u[:, 7] < .5, edge, SIZE-edge)
        vertical = u[:, 4] < .5
        goal[vertical] = goal[vertical].flip(1)
    elif world == 4:
        p[:, 0] = 6 + 4*u[:, 0]
        goal[:, 0] = 22 + 4*u[:, 4]
        mirror = u[:, 6] < .5
        p[mirror, 0] = SIZE-p[mirror, 0]
        goal[mirror, 0] = SIZE-goal[mirror, 0]
    elif world == 5:
        p[:, 0] = SIZE/2
        v = .45*v
        goal[:, 0] = SIZE/2 + 8 + 4*u[:, 4]
        goal[:, 1] = p[:, 1]
    # 防止测试球一开场就碰到目标。交互时则尊重拖动位置。
    near = (goal-p).norm(dim=-1) < 4
    while near.any():
        goal[near] = 7 + 18*torch.rand(int(near.sum()), 2, generator=rng)
        near = (goal-p).norm(dim=-1) < 4
    return p, v, goal


def advance(p, v, world):
    if world == 2:
        v = .92*v
    elif world == 3:
        v = v + v.new_tensor([0., .045])
    elif world == 4:
        # 挡板对球心生效。以帧内穿过中央线的时刻判断，不能从板的一侧穿到另一侧。
        vx = v[:, 0]
        dt = (SIZE/2-p[:, 0]) / torch.where(vx == 0, 1., vx)
        y = p[:, 1]+dt*v[:, 1]
        hit = (vx != 0) & (dt > 0) & (dt <= 1) & (y >= 9) & (y <= 23)
        p = torch.stack((torch.where(hit, SIZE-p[:, 0], p[:, 0]), p[:, 1]), 1)
        v = torch.stack((torch.where(hit, -vx, vx), v[:, 1]), 1)
    return step(p, v)


def judge(path, goal):
    inside = (path-goal[:, None]).norm(dim=-1) <= TARGET_RADIUS
    streak = inside.unfold(1, HOLD, 1).all(-1)
    hit = streak.any(1)
    frames = torch.where(hit, streak.long().argmax(1)+HOLD, path.size(1))
    return hit, frames
