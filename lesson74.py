"""第74课。两条首推分别执行，封存各自排序后才揭晓同一组故障。"""
from contextlib import closing

import torch

import lesson74_eval as job
from lesson43_plan import GPU
from lesson54 import select
from lesson54_world import disturbance, frozen, lab
from lesson74_value import ARMS, WEIGHTS, WIDTHS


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
    old = job.baseline(models, controllers, op, wall, gpu, job.references(), seed, 0)
    model = job.load_model()
    full, _ = job.plan(model, models, controllers, op, wall, old, gpu)
    d = {k: val[0] for k, val in full.items()}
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

    reasons = ("固定采用 0 号。", "放行时采用 8 号，否则沿用原池首选。", "沿用第 73 课的自主扩池与纠错。",
               "第 73 课重查全部获准候选。", "同一批获准候选改用统一评分器。",
               "九条路线使用同一评分器。", "在新观察上重建九条候选并统一评分。",
               "只有第二名向第一名挑战。", "原第二至第四名分别挑战第一名。",
               "所有备选独立挑战同一位第一名。", "固定首推后允许全池挑战。")
    plays = []
    for i, arm in enumerate(ARMS):
        log, options = trials[arm]
        order = d["order"][i, :d["allowed"][i]].tolist()
        before = d["before"][arm].tolist() if WIDTHS[i] else order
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
        scores = d["oldScores"][i] if i < 4 else d["raw"][arm]
        choices = [dict(c, score=float(scores[k])) for k, c in enumerate(options)]
        duel = [dict(route=before[k], prob=d["probability"][arm, k-1].tolist(), net=float(d["net"][arm, k-1]))
                for k in range(1, WIDTHS[i])]
        plan = dict(choice=j, choices=choices, order=order, before=before, active=bool(arm),
                    first=d["action"].tolist(), probe=d["probe"].tolist(), challenge=duel,
                    menu=d["menu"].tolist(), margin=model["margin"], weights=WEIGHTS,
                    values=d["values"][arm].tolist() if i >= 4 else None,
                    anchor=int(d["anchor"]), realCap=float(ratio[1]),
                    test=dict(ratio=float(test[0]), angle=float(test[1])))
        entry.update(plan=plan, opening=None, feedback=feedback, strict=options[j]["strict"])
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
