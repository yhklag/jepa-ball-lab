"""单独复核上一课的 19 局，不改考题、推力、时钟或第三推，只替换第二推信息项。"""
from contextlib import closing

import torch

import lesson38
from lesson36 import centers
from lesson36_world import judge
from lesson38_opencl import Planner
from lesson38_plan import mirrors, propose, risk
from lesson38_world import exam, move
from lesson39_plan import information
from physics import CONTEXT, render


@torch.no_grad()
def replay(models, gpu, seed):
    op, wall = exam(1024, seed, 1, "cpu")
    plain, reward = [lesson38.play(models, op, wall, i, gpu) for i in (4, 5)]
    # 第二推可用的全部信息来自首段画面。复用第 38 课的 16 个假设、候选库和原评分。
    first = plain["path"][:, :16]
    state = plain["estimates"][0]
    target = render(op[2])
    goal = centers(target)
    actions = propose(models, render(first[:, -CONTEXT:]), target, state, goal)
    table = gpu(state["pos"], state["vel"], goal, mirrors(goal), actions, state["walls"], True)
    trials = torch.minimum(table[..., :1], table[..., 2:]+.025)
    scores = risk(trials.transpose(-1, -2)).amin(-1)
    entropy, value = information(trials, table[..., 1])
    row = torch.arange(len(wall))
    for ref, bonus in ((plain, 0.), (reward, .08*entropy)):
        chosen = actions[row, (scores-bonus).argmin(1)]
        assert torch.equal(chosen, ref["steps"][1]["action"])
    chosen = actions[row, (scores-.9*value).argmin(1)]
    # 真实执行才使用裁判速度。只给规划器传观测。
    p, v, _ = op
    _, v, _ = move(p, v+plain["steps"][0]["action"], wall)
    second, v, _ = move(first[:, -1], v+chosen, wall)
    xy = render(torch.cat([first[:, -1:], second], 1))
    obs = [lesson38.observe(render(torch.cat([p[:, None], first], 1))), lesson38.observe(xy)]
    last = lesson38.plan(models, xy[:, -CONTEXT:], target, lesson38.infer(obs), 4, 2, gpu)["action"]
    third, _, _ = move(second[:, -1], v+last, wall)
    result, _ = judge(torch.cat([first, second, third], 1), op[2])
    a, b = plain["hit"], reward["hit"]
    lost, saved = a & ~b, b & ~a
    def ids(mask):
        return mask.nonzero()[:, 0].tolist()
    return dict(seed=seed, lost=ids(lost), saved=ids(saved), recovered=ids(lost & result),
                kept=ids(saved & result), newLosses=ids(a & b & ~result),
                newWins=ids(~a & ~b & result), hits=[int(t.sum()) for t in (a, b, result)])


def check(teams):
    with closing(Planner()) as gpu:
        rows = [replay(m, gpu, 39801+i) for i, m in enumerate(teams)]
    totals = {k: sum(len(r[k]) for r in rows) for k in
              ("lost", "saved", "recovered", "kept", "newLosses", "newWins")}
    assert totals["lost"] == 19 and totals["saved"] == 13
    return dict(**totals, batches=rows, hits=[sum(h) for h in zip(*(r["hits"] for r in rows))])
