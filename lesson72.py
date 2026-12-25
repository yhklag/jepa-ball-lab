"""第72课。只看开场先决定复核和停算，再揭晓四种执行结果。"""
from contextlib import closing
import json

import torch

from lesson43_plan import GPU
from lesson54 import select
import lesson72_value as review
import lesson72_eval as experiment
from lesson71_eval import load_model as load71
from lesson70_eval import load_model as load70
from lesson69_eval import load_model as load69
from lesson68_eval import load_model as load68
from lesson67_eval import load_model as load67
from lesson64_eval import load_model as load64
from lesson65_eval import load_model as load65
from lesson66_eval import load_model as load66
from lesson60_eval import NETWORK, decide, prepare, references, last, v58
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
    model59, (old, previous, refs) = references()
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    d = prev.forecasts(models, controllers, op, wall, gpu, expand=expand)
    visible = combine(d, extra(models, controllers, op, wall, gpu))
    ref = v58.decide(old, previous, visible, prepare(refs, op, wall, visible, gpu))
    ranked = decide(model, visible, last.decide(model59, visible, ref, seed, 2))
    prior = ((load64(), load65()), load66())
    upstream = load69(), (load68(), load67(), prior)
    model70, current = load70(), experiment.load_model()
    opened = lab.opening(op, wall)
    old_rank = review.prior70.decide(model70, upstream, visible, ranked, opened, gpu)
    baseline = review.prior.review(load71(), model70, visible, old_rank, opened, gpu)
    ranked = review.review(current, visible, baseline, opened, gpu)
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
    options = []
    for j, a in enumerate(pool):
        passed = y["strict"].view(4, 9)[:, j].tolist()
        scored = y["hit"].view(4, 9)[:, j].tolist()
        options.append(dict(name=names[j], action=a[:2].tolist(), at=16+int(a[2]), passed=passed,
                            scored=scored, strict=passed[fault], hit=scored[fault], proof=bool(proof[j]),
                            caps=ranked["caps"][0, j].tolist(), rank=float(ranked["rank"][0, j]),
                            baseScore=float(ranked["normal"][0, j]), testScore=float(ranked["same"][0, j])))
    reasons = ("固定采用0号。", "有扩充方案时采用8号，否则用原八条中的首选。",
               "按第71课的风险净分自选九次复核对象，最后选最高分。", "沿用第71课逐条对照0号的风险估计，不追加预演。",
               "估计选择每条路线时，有别的路能赢而这条路会输的风险。",
               "在后悔估计上加入四条间的两两净胜比较。",
               "固定挡板样本，试完三轮不同的限幅。", "固定挡板样本，领先幅度足够时就停。",
               "上轮分不开或与榜首冲突时换挡板样本，算满三轮。",
               "按需换挡板样本，剩余轮次不可能改变榜首时提前停止。")
    plays = []
    for i, reason in enumerate(reasons):
        order = ranked["order"][0, i, :ranked["counts"][0, i]].tolist()
        order = order[:1 if i < 2 else 4]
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
                    anchor=int(ranked["anchor"][0]), realCap=float(ratio[1]),
                    weights=review.WEIGHTS, fee=current["calibration"]["pair"]["fee"],
                    fee4=current["calibration"]["solo"]["fee"],
                    **{k: ranked[k][0].tolist() for k in experiment.FIELDS[9:]},
                    test=dict(ratio=float(test[0, 0]), angle=float(test[0, 1])))
        entry.update(plan=plan, opening=None, feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
