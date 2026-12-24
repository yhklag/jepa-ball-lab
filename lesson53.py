"""第53课。七个候选保持不变；排名时不接收真实干扰和执行结果。"""
from contextlib import closing
import json

import torch

import lesson44 as lab
import lesson53_value as value
import lesson53_world as env
from experiment import RUNS
from lesson43_plan import GPU
from lesson46 import frozen
from lesson50_world import disturbance

NETWORK = RUNS / "lesson53_value.json"
REPORT = RUNS / "lesson53.json"
POLICIES = ("完整旧计划", "第52课评分", "同控制器预演", "实测价值", "成对排序", "保留退路")


def decide(model, x, base, matched):
    v = value.predict(model, x)
    fixed = -torch.arange(7).float().expand_as(base)
    scores = torch.stack([fixed, base, matched, v["value"], v["rank"], v["safe"]], 1)
    order = scores.argsort(dim=2, descending=True, stable=True)
    return dict(order=order, scores=scores, raw=v["raw"], prob=v["prob"])


def choices(result, pool, strict, hit, i):
    order = result["order"][0, i].tolist()
    options = []
    for j, row in enumerate(pool[0]):
        score = result["scores"][0, :, j]
        options.append(dict(name=f"网络 · {j}" if j else "旧计划", action=row[:2].tolist(),
                            at=16+int(row[2]), score=float(score[i]), base=float(score[1]),
                            matched=float(score[2]), value=float(score[3]), rank=float(score[4]),
                            safe=float(score[5]), raw=float(result["raw"][0, j]),
                            prob=float(result["prob"][0, j]), strict=bool(strict[j]), hit=bool(hit[j])))
    return dict(choices=options, order=order, choice=order[0])


def interactive(seed, world, goal, fault):
    # 交互与批量使用同一推演后端。没有可用的 AMD 设备时允许在 CPU 上重算。
    try:
        gpu = GPU()
    except (ImportError, OSError, RuntimeError):
        return run_experiment(seed, world, goal, fault)
    with closing(gpu):
        return run_experiment(seed, world, goal, fault, gpu=gpu)


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    model = json.loads(NETWORK.read_text("utf8"))
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    d = env.forecasts(models, controllers, op, wall, gpu)
    result = decide(model, d["x"], d["base"], d["matched"])
    _, ratio, angle = disturbance(1, seed, fault)
    # 揭晓时允许检查七个真实结局。到此才拿执行器的比例和角度。
    start = tuple(x.expand(7, -1) for x in op)
    boards = wall.expand(7, -1)
    log = env.base.play(models, controllers, start, boards, lab.opening(start, boards),
                        d["pool"][0], ratio.expand(7), angle.expand(7), gpu)
    y = lab.evaluate_route(start, boards, log, torch.full((7,), world))
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None

    def single(z, index):
        if torch.is_tensor(z):
            return z[index:index+1] if z.ndim and len(z) == 7 else z
        if isinstance(z, list):
            return [single(x, index) for x in z]
        if isinstance(z, dict):
            return {k: single(v, index) for k, v in z.items()}
        return z

    reasons = ("固定执行第 45 课原指令。", "沿用上课综合分排名。", "在假想现场也调用实际末推控制器。",
               "用真实训练结局学习每条候选的绝对价值。", "用同一开场两条路线的胜负学习先后。",
               "给 0 号旧指令增加校准集选定的保护分。")
    plays = []
    for i, reason in enumerate(reasons):
        plan = choices(result, d["pool"], y["strict"], y["hit"], i)
        j = plan["choice"]
        selected = single(log, j)
        entry = lab.describe43(selected, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, selected)[0])
        for step, label, text in zip(entry["steps"], ["近端探测", plan["choices"][j]["name"], "末推重规划"],
                                     ["六组固定同一首推。", reason, "第 45 课控制器依据实际观察选末推。"],
                                     strict=True):
            step.update(name=label, reason=text)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        step = entry["steps"][1]
        feedback = dict(planned=d["pool"][0, j, :2].tolist(), executed=step["action"], at=step["at"],
                        ratio=float(ratio[0]), angle=float(angle[0]))
        entry.update(plan=plan, opening=None, feedback=feedback, strict=bool(y["strict"][j]))
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays, backend="OpenCL" if gpu is not None else "CPU")
