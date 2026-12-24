"""第59课。锁定对手、排名和改道决定，再执行选择与反事实对照。"""
from contextlib import closing
import json

import torch

from lesson43_plan import GPU
from lesson54 import select
from lesson56_value import state_of
from lesson59_eval import NETWORK, decide, prepare, references, last
from lesson56_world import combine, env, extra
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
    old, previous, refs = references()
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    d = prev.forecasts(models, controllers, op, wall, gpu, expand=expand)
    visible = combine(d, extra(models, controllers, op, wall, gpu))
    ref = last.decide(old, previous, visible, prepare(refs, op, wall, visible, gpu))
    ranked = decide(model, visible, ref, seed, 2)
    pool = ranked["pool"][0]
    test = ranked["test"]
    proof = env.execute(models, controllers, op, wall, torch.tensor([world]), pool[None],
                        test[:, 0], test[:, 1], gpu)["strict"][0]
    # 先固定四种条件下共用的排序，再生成同一局的四套反事实结果。
    _, ratio, angle = [torch.cat(v) for v in zip(*(disturbance(1, seed, f) for f in range(4)))]
    start = tuple(x.expand(36, -1) for x in op)
    boards = wall.expand(36, -1)
    log = prev.base.play(models, controllers, start, boards, lab.opening(start, boards),
                         pool.repeat(4, 1), ratio.repeat_interleave(9), angle.repeat_interleave(9), gpu)
    y = lab.evaluate_route(start, boards, log, torch.full((36,), world))
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None
    names = ["旧计划", *[f"网络 · {j}" for j in range(1, 7)], "既有搜索", "扩充方案"]
    actual = int(state_of(y["strict"].reshape(1, 4, 9))[0])
    options = []
    for j, a in enumerate(pool):
        passed = y["strict"].view(4, 9)[:, j].tolist()
        scored = y["hit"].view(4, 9)[:, j].tolist()
        options.append(dict(name=names[j], action=a[:2].tolist(), at=16+int(a[2]), passed=passed,
                            scored=scored, strict=passed[fault], hit=scored[fault], proof=bool(proof[j]),
                            caps=ranked["caps"][0, j].tolist(), point=float(ranked["point"][0, j]),
                            rank=float(ranked["rank"][0, j]), members=ranked["members"][0, j].tolist(),
                            baseScore=float(ranked["normal"][0, j]), testScore=float(ranked["same"][0, j])))
    reasons = ("固定采用0号。", "允许扩充就选8号，否则采用原八条中的首选。", "沿用第58课分歧拒绝。",
               "学习8号对所有旧候选的胜负，再挑战首选。", "只用原八条实际首选训练，限幅下预估收益为正才换8号。",
               "逐条估计任务得分比例。", "直接学同局高分方案排在低分方案前面。",
               "随机决定哪些开场改道。", "按五个网络的平均分差分配名额。", "按平均分差减去标准差分配名额。",
               "只看本局扣除分歧后的分差是否高于冻结门槛。")
    plays = []
    for i, reason in enumerate(reasons):
        order = ranked["order"][0, i, :ranked["counts"][0, i]].tolist()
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
        plan = dict(choice=j, choices=choices, order=order,
                    anchor=int(ranked["anchor"][0]), proposal=int(ranked["proposal"][0]),
                    hasCap=float(ranked["stages"][0, 0]), givenCap=float(ranked["stages"][0, 1]),
                    cut=previous[0]["cut"], margin=model["margin"], ratios=ranked["ratios"][0].tolist(),
                    realCap=float(ratio[1]), opponent=int(ranked["opponent"][0]),
                    seats=2, positions=ranked["positions"][0].tolist(), deltas=ranked["deltas"][0].tolist(),
                    **{k: float(ranked[k][0]) for k in ("gain", "drop", "bestGain", "bestDrop",
                                                       "mean", "sd", "lower")},
                    state=int(ranked["state"][0]), actual=actual,
                    test=dict(ratio=float(test[0, 0]), angle=float(test[0, 1])))
        entry.update(plan=plan, opening=None, feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
