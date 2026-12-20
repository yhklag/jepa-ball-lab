"""第五课的场地和单次物理执行。仅用标准库，回放时也能换目标并执行动作。"""

import math

TARGET_RADIUS = 3.0
# 第 4 帧的位置、推之前的速度、默认目标。前三帧均未撞墙。
SCENES = [
    ((11., 19.), (0.72, 0.18), (24., 9.)),
    ((20., 12.), (0.78, -0.42), (20., 22.)),
    ((12., 12.), (0.65, 0.47), (20., 18.)),
    ((21., 20.), (0.72, 0.62), (5., 5.)),
]
# 动作是一次性速度增量，单位为像素/帧。向右为零度，顺时针旋转。
ACTIONS = [(0., 0.)] + [
    (power * math.cos(i * math.pi / 8), power * math.sin(i * math.pi / 8))
    for power in (0.35, 0.70, 1.05, 1.40) for i in range(16)
]


def execute(scene, action):
    """从开场原状态执行选定动作一次。目标不影响物理，不参与这里的计算。"""
    if (type(scene) is not int or not 0 <= scene < len(SCENES)
            or type(action) is not int or not 0 <= action < len(ACTIONS)):
        raise ValueError("无效的开场或动作编号")
    start, initial, _ = SCENES[scene]
    position = list(start)
    velocity = [v + dv for v, dv in zip(initial, ACTIONS[action])]
    path = []
    for _ in range(12):
        for axis in (0, 1):
            position[axis] += velocity[axis]
            # 与 physics.rollout 相同的 32 × 32 场地和 1.6 像素球半径。
            if position[axis] < 1.6 or position[axis] > 30.4:
                wall = 1.6 if position[axis] < 1.6 else 30.4
                position[axis] = 2 * wall - position[axis]
                velocity[axis] *= -1
        path.append(position.copy())
    return {"xy": path}
