"""第75课。只能用开场图像选首推，揭晓后才能比较另一种首推的执行结果。"""
from contextlib import closing

import torch

import lesson74_eval as job
import lesson75_eval as report
import lesson75_value as value
import lesson75_world as stage
from lesson43_plan import GPU
from lesson54 import select
from lesson54_world import disturbance, frozen, lab
from lesson74_value import WEIGHTS


def interactive(seed, world, goal, fault):
    try:
        gpu = GPU()
    except (ImportError, OSError, RuntimeError):
        return run_experiment(seed, world, goal, fault)
    with closing(gpu):
        return run_experiment(seed, world, goal, fault, gpu=gpu)


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    previous, model = job.load_model(), report.load_model()
    old = stage.reference(models, controllers, op, wall, gpu, job.references())
    full = stage.observe(op, wall, old, models, controllers, gpu)
    selection, details = value.decide(model, previous, full["obs"], full["x"], full["simple"])
    d = {k: val[0] for k, val in {**full, **selection}.items()}
    _, ratio, angle = [torch.cat(v) for v in zip(*(disturbance(1, seed, f) for f in range(4)))]
    test = d["test"]
    start = tuple(x.expand(36, -1) for x in op)
    boards = wall.expand(36, -1)
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None
    names = ["控制器原提议", *[f"网络 · {j}" for j in range(1, 7)], "既有搜索", "扩充方案"]
    trials = []
    for arm in range(2):
        pool, first = d["pool"][arm], d["action"][arm]
        proof = job.execute(models, controllers, op, wall, torch.tensor([world]), first[None], pool[None],
                            test[0:1], test[1:2], gpu)["strict"][0]
        log = job.play(models, controllers, start, boards, first.expand(36, -1),
                       pool.repeat(4, 1), ratio.repeat_interleave(9), angle.repeat_interleave(9), gpu)
        y = lab.evaluate_route(start, boards, log, torch.full((36,), world))
        options = []
        for j, a in enumerate(pool):
            passed = y["strict"].view(4, 9)[:, j].tolist()
            scored = y["hit"].view(4, 9)[:, j].tolist()
            options.append(dict(name=names[j], action=a[:2].tolist(), at=16+int(a[2]), passed=passed,
                                scored=scored, strict=passed[fault], hit=scored[fault], proof=bool(proof[j])))
        trials.append((log, options))

    reasons = ("沿用 0 号。", "放行时采用 8 号，否则沿用原池首选。", "第 74 课主动首推与全池挑战。",
               "训练时只见固定首推。", "在主动首推后使用固定经验。", "两种首推各占训练样本的一半。",
               "按主动首推的经验校准。", "按固定首推的经验校准。", "按需探索后选综合分最高的路线。",
               "普通抽样训练挑战网络。", "后排独胜样本被更频繁抽到，再用原比例校准。")
    gate = dict(gain=d["gateProb"][0].tolist(), loss=d["gateProb"][1].tolist(), net=float(d["gateNet"]),
                margin=model["threshold"], active=bool(d["arm"][8]), located=d["location"].bool().tolist())
    plays = []
    for i, arm in enumerate(d["arm"].tolist()):
        detail = details[i]
        log, options = trials[arm]
        order = d["order"][i, :1 if i < 2 else 9].tolist()
        before = detail["before"][0].tolist() if detail else order
        j = order[0]
        selected = select(log, 9*fault+j)
        entry = lab.describe43(selected, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, selected)[0])
        first_name = "主动探测" if arm else "固定首推"
        notes = ("从开场图像选择更能区分快慢板的动作，分歧不足就保留原推力。" if arm else "沿用近端首推。",
                 reasons[i], "在第 48 帧用本路线的实际观察重算末推。")
        for step, name, text in zip(entry["steps"], [first_name, names[j], "末推重规划"], notes, strict=True):
            step.update(name=name, reason=text)
        entry["reads"][0]["detail"] = notes[0]
        step = entry["steps"][1]
        feedback = dict(planned=options[j]["action"], executed=step["action"], at=step["at"],
                        ratio=float(ratio[fault]), angle=float(angle[fault]))
        scores = detail["score"][0] if detail else d["simpleScores"][i]
        choices = [dict(c, score=float(scores[k])) for k, c in enumerate(options)]
        duel = []
        if detail and detail["net"] is not None:
            duel = [dict(route=before[k+1], prob=detail["chance"][0, k].tolist(), net=float(detail["net"][0, k]))
                    for k in range(8)]
        plan = dict(choice=j, choices=choices, order=order, before=before, active=bool(arm),
                    first=d["action"].tolist(), probe=d["probe"].tolist(), challenge=duel, gate=gate,
                    margin=detail["margin"] if duel else None, weights=WEIGHTS,
                    values=detail["p"][0].tolist() if detail else None,
                    anchor=int(d["anchor"]), realCap=float(ratio[1]),
                    test=dict(ratio=float(test[0]), angle=float(test[1])))
        entry.update(plan=plan, opening=None, feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
