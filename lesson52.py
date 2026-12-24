"""第52课。每条路线都从同一开场重新执行，故障揭晓不改变计划。"""
import json

import torch

import lesson44 as lab
import lesson52_world as world
from experiment import RUNS
from lesson46 import frozen
from lesson50_world import disturbance
from lesson52_plan import POLICIES

NETWORK = RUNS / "lesson52_net.json"
REPORT = RUNS / "lesson52.json"


def describe(d, i):
    if not i:
        return None
    names = ["旧计划", "极坐标", "极坐标", "极坐标", "局部调整", "局部调整", "局部调整"]
    if i >= 3:
        names[1:] = [("打乱连接" if i == 4 else "网络")+" · "+str(k+1) for k in range(6)]
    choices = []
    for j, name in enumerate(names):
        row = (0, i, j)
        a = d["pools"][row]
        normal, low, failed, turn = d["scores"][row].tolist()
        choices.append(dict(name=name, action=a[:2].tolist(), at=16+int(a[2]),
                            normal=normal, limit=low, failed=failed, turn=turn,
                            short=float(d["short"][row]), score=float(d["total"][row])))
    return dict(choices=choices, choice=int(d["choice"][0, i]), proposed=int(d["proposed"][0, i]),
                kept=i == 5 and bool(d["veto"][0]))


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    return replay(seed, world, goal, fault, gpu)


def replay(seed, kind, goal, fault, gpu):
    model = json.loads(NETWORK.read_text("utf8"))
    (p, v, _), wall = lab.exam(1, seed, kind)
    op = p, v, p.new_tensor([goal])
    models, controllers = lab.interactive(), frozen()
    prep = world.prepare(models, controllers, op, wall, gpu)
    d = world.decide(model, prep, gpu, model["margin"])
    _, ratio, angle = disturbance(1, seed, fault)
    alt = lab.uniform(wall) if kind == 4 else lab.frozen(wall) if kind else None
    plays, cache = [], {}
    reasons = ("沿用第 45 课的完整计划。", "只按第 48 帧能获得的证据和位置选择。",
               "同一组动作，改为模拟末推之后的结果。", "网络直接生成六条指令，再推演到终局。",
               "保持输入不变，打乱隐层到输出层的连接。", "保留旧指令，新提议必须通过保护条件。")
    for i, name in enumerate(POLICIES):
        act = d["actions"][:, i]
        key = tuple(act[0].tolist())
        if key not in cache:
            cache[key] = world.play(models, controllers, op, wall, prep[0], act, ratio, angle, gpu)
        log = cache[key]
        entry = lab.describe43(log, op, alt, 3)
        if kind == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, log)[0])
        entry["strict"] = bool(lab.evaluate_route(op, wall, log, torch.tensor([kind]))["strict"][0])
        plan = describe(d, i)
        middle = plan["choices"][plan["choice"]]["name"] if plan else name
        for step, label, reason in zip(entry["steps"], ["近端探测", middle, "末推重规划"],
                                       ["六组沿用同一首推。", reasons[i],
                                        "根据真实回执和图像，调用第 45 课末推控制器。"], strict=True):
            step.update(name=label, reason=reason)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        step = entry["steps"][1]
        feedback = dict(planned=act[0, :2].tolist(), executed=step["action"], at=step["at"],
                        ratio=float(ratio[0]), angle=float(angle[0]))
        entry.update(plan=plan, opening=None, feedback=feedback)
        plays.append(entry)
    return dict(seed=seed, world=kind, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if kind else [],
                plays=plays)
