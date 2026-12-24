"""第55课。先预测共同成功、审查和排序，再逐一揭晓四种条件的实际轨迹。"""
from contextlib import closing
import json

import torch

from lesson43_plan import GPU
from lesson54 import NETWORK as PREVIOUS, select
from lesson55_eval import NETWORK, rank
from lesson55_world import IDS, challenge
from lesson54_world import disturbance, expand, frozen, lab, prev


def interactive(seed, world, goal, fault):
    try:
        gpu = GPU()
    except (ImportError, OSError, RuntimeError):
        return run_experiment(seed, world, goal, fault)
    with closing(gpu):
        return run_experiment(seed, world, goal, fault, gpu=gpu)


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    model = json.loads(NETWORK.read_text("utf8"))
    previous = json.loads(PREVIOUS.read_text("utf8"))
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    d = prev.forecasts(models, controllers, op, wall, gpu, expand=expand)
    pressure = challenge(lab.opening(op, wall), d["pool"][:, IDS], gpu)
    ranked = rank(model, previous, d, pressure)
    pool = d["pool"][0]
    # 先固定四种条件下共用的排序，再生成同一局的四套反事实结果。
    _, ratio, angle = [torch.cat(v) for v in zip(*(disturbance(1, seed, f) for f in range(4)))]
    start = tuple(x.expand(36, -1) for x in op)
    boards = wall.expand(36, -1)
    log = prev.base.play(models, controllers, start, boards, lab.opening(start, boards),
                         pool.repeat(4, 1), ratio.repeat_interleave(9), angle.repeat_interleave(9), gpu)
    y = lab.evaluate_route(start, boards, log, torch.full((36,), world))
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None
    names = ["旧计划", *[f"网络 · {j}" for j in range(1, 7)], "随机变体", "主动生成"]
    options = [None]*len(pool)
    for k, j in enumerate(IDS):
        a = pool[j]
        result = {key: ranked[key][0, k].tolist() for key in
                  ("values", "goals", "joint", "triple", "allFour", "gain", "loss", "net")}
        passed = y["strict"].view(4, 9)[:, j].tolist()
        scored = y["hit"].view(4, 9)[:, j].tolist()
        options[j] = dict(name=names[j], action=a[:2].tolist(), at=16+int(a[2]), passed=passed,
                          scored=scored, strict=passed[fault], hit=scored[fault], **result)
    reasons = ("沿用第 45 课的原指令。", "按第 54 课的鲁棒分排名。", "保留第 54 课的原方案保护分。",
               "直接学习正常和限幅均严格通过的概率，与鲁棒分融合。",
               "再比较换掉原方案可能救回和改坏的概率。", "用八种固定故障审查候选。",
               "先试四种故障，再沿最弱方向追加四次测试，重新排名。",
               "主动审查后，只有超过保护分才改道。")
    plays = []
    for i, reason in enumerate(reasons):
        order = [IDS[k] for k in ranked["order"][0, i].tolist()]
        j = order[0]
        selected = select(log, 9*fault+j)
        entry = lab.describe43(selected, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, selected)[0])
        for step, name, text in zip(entry["steps"], ["近端探测", names[j], "末推重规划"],
                                    ["各组固定同一首推。", reason, "按第 48 帧的实际观察选择末推。"], strict=True):
            step.update(name=name, reason=text)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        step = entry["steps"][1]
        feedback = dict(planned=options[j]["action"], executed=step["action"], at=step["at"],
                        ratio=float(ratio[fault]), angle=float(angle[fault]))
        choices = [None]*len(pool)
        for k, number in enumerate(IDS):
            stress = pressure[0, 0 if i == 5 else 1, k, :4].tolist()
            choices[number] = dict(options[number], score=float(ranked["scores"][0, i, k]),
                                   stress=dict(zip(("ratio", "angle", "drop", "adjust"), stress)))
        entry.update(plan=dict(choice=j, choices=choices, order=order), opening=None,
                     feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
