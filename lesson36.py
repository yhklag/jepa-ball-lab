"""第三十六课。目标和观测各自渲染成图。网络执行时只接收像素编码，不读取出题参数。"""
from functools import lru_cache

import torch
from torch import nn

from experiment import RUNS
from lesson4 import frozen_encoder
from lesson5 import history
from lesson36_world import INTERVAL, TURNS, advance, judge, limit, scene
from model import DIM
from physics import CONTEXT, SIZE, render

METHODS = ("绝对目标", "绝对＋预测", "相对变化", "变化＋预测", "几何对照")
REPORT = RUNS / "lesson36.json"
WEIGHTS = RUNS / "lesson36.pt"


class Controller(nn.Module):
    def __init__(self, relative):
        super().__init__()
        self.relative = relative
        self.state = nn.Sequential(nn.Linear(CONTEXT*DIM, 96), nn.SiLU(), nn.Linear(96, 64))
        self.actor = nn.Sequential(nn.Linear(64+DIM, 96), nn.SiLU(),
                                   nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))
        self.impulse = nn.Linear(2, 64, bias=False)
        self.transition = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.readout = nn.Linear(64, DIM)

    def observe(self, past):
        # 两类策略都保留最后一帧和三次视觉变化。放大小帧差，便于读取运动。
        return self.state(torch.cat([past[:, -1], 8*past.diff(dim=1).flatten(1)], 1))

    def act(self, state, current, target):
        wish = target-current if self.relative else target
        return limit(self.actor(torch.cat([state, wish], 1)))

    def future(self, state, push):
        # 只施加一次试验冲量，随后共享同一个转移函数。这里看不到目标或专家答案。
        x = state+self.impulse(push)
        for _ in range(4):
            x = x + self.transition(x)
        return self.readout(x)


def centers(images):
    grid = torch.arange(SIZE, device=images.device, dtype=images.dtype)+.5
    return torch.stack((images.sum(-2) @ grid, images.sum(-1) @ grid), -1) / images.sum((-2, -1))[..., None]


def decide(encoder, net, images, target):
    if net is None:
        xy = centers(images)
        speed = (xy[:, -1]-xy[:, 0])/(CONTEXT-1)
        return limit((centers(target)-xy[:, -1])/14-speed)
    past = encoder.encode(images)
    return net.act(net.observe(past), past[:, -1], encoder.encode(target))


@torch.no_grad()
def play(encoder, net, opening, goal, world, *, shown=None):
    """每隔十六帧重新看四帧。批量模拟补齐尾部，成绩、费用与交互轨迹只记到首次达标。"""
    p, v = opening
    past = history(p, v)
    target = render(goal if shown is None else shown)
    path, actions = [], []
    for turn in range(TURNS):
        if turn:
            past = torch.stack(path[-CONTEXT:], 1)
        push = decide(encoder, net, render(past), target)
        actions.append(push)
        v = v+push
        for _ in range(INTERVAL):
            p, v = advance(p, v, world)
            path.append(p)
    path = torch.stack(path, 1)
    hit, frames = judge(path, goal)
    return dict(actions=torch.stack(actions, 1), path=path, hit=hit, frames=frames)


def load_team(states, device):
    team = []
    for i, state in enumerate(states):
        net = Controller(i >= 2)
        net.load_state_dict(state)
        team.append(net.eval().to(device))
    return team + [None]


@lru_cache(maxsize=1)
def interactive():
    torch.set_num_threads(2)
    encoder, _ = frozen_encoder()
    states = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    return encoder, load_team(states[0], "cpu")


def run_experiment(seed, world, goal):
    encoder, team = interactive()
    p, v, _ = scene(1, seed, world)
    plays = []
    for net in team:
        result = play(encoder, net, (p, v), torch.tensor([goal], dtype=p.dtype), world)
        frames = int(result["frames"][0])
        plays.append(dict(hit=bool(result["hit"][0]), frames=frames,
                          actions=result["actions"][0, :(frames-1)//INTERVAL+1].tolist(),
                          path=result["path"][0, :frames].tolist()))
    past = history(p, v)
    now = encoder.encode(render(past))[0, -1]
    target = encoder.encode(render(p.new_tensor([goal])))[0]
    return dict(seed=seed, world=world, goal=goal, past=past[0].tolist(), plays=plays,
                features=[now.tolist(), target.tolist(), (target-now).tolist()])
