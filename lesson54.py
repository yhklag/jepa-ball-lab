"""第54课。交互界面先算一遍决策，四种实际执行只用于事后核对。"""
from contextlib import closing
import json

import torch

from experiment import RUNS
from lesson43_plan import GPU
from lesson53 import NETWORK as PREVIOUS
from lesson54_value import POLICIES, decide
from lesson54_world import disturbance, expand, frozen, lab, prev

NETWORK = RUNS / "lesson54_value.json"
REPORT = RUNS / "lesson54.json"


def interactive(seed, world, goal, fault):
    try:
        gpu = GPU()
    except (ImportError, OSError, RuntimeError):
        return run_experiment(seed, world, goal, fault)
    with closing(gpu):
        return run_experiment(seed, world, goal, fault, gpu=gpu)


def select(log, j):
    if isinstance(log, list):
        return [select(x, j) for x in log]
    if isinstance(log, dict):
        return {key: select(v, j) for key, v in log.items()}
    if torch.is_tensor(log) and log.ndim and len(log) == 36:
        return log[j:j+1]
    return log


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    model = json.loads(NETWORK.read_text("utf8"))
    previous = json.loads(PREVIOUS.read_text("utf8"))
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    d = prev.forecasts(models, controllers, op, wall, gpu, expand=expand)
    ranked = decide(model, previous, d["x"])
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
    options = []
    for j, a in enumerate(pool):
        result = {key: ranked[key][0, j].tolist() for key in ("values", "goals", "mixed", "mean", "robust")}
        passed = y["strict"].view(4, 9)[:, j].tolist()
        scored = y["hit"].view(4, 9)[:, j].tolist()
        options.append(dict(name=names[j], action=a[:2].tolist(), at=16+int(a[2]), passed=passed,
                            scored=scored, strict=passed[fault], hit=scored[fault], **result))
    reasons = ("沿用第 45 课的原指令。", "复用上一课的成对排序和保护分。",
               "不区分四种条件，直接预测平均价值。", "分别估计四种价值，再按训练分布加权。",
               "兼顾正常与限幅，特别留意两者中较低的价值。", "从十二条变体随机抽取一条参加鲁棒排序。",
               "先按模拟结果选出一条新指令，再和七条原指令共同排序。", "给原指令加上校准集选定的保护分。")
    plays = []
    for i, reason in enumerate(reasons):
        order = [j for j in ranked["order"][0, i].tolist() if j >= 0]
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
        choices = [dict(c, score=float(ranked["scores"][0, i, k])) for k, c in enumerate(options)]
        entry.update(plan=dict(choice=j, choices=choices, order=order), opening=None,
                     feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
