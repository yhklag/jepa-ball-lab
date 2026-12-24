"""第51课。七组共享开场和一次隐藏故障，逐帧展示计划、回执与实际轨迹。"""
import torch

import lesson44 as lab
import lesson50_value as previous
import lesson51_plan as plan
import lesson51_world as world51
from experiment import RUNS
from lesson46 import NAMES, opening
from lesson50_report import evaluate
from lesson50_world import disturbance, resources, tree

REPORT = RUNS / "lesson51.json"
MARGIN = .37
THRESHOLD = .72


def describe(r):
    choices = []
    for j in range(2+int(r["generated"][0])):
        normal, reduced, failed, turned = r["values"][0, j].tolist()
        choices.append(dict(name=plan.NAMES[j], action=r["actions"][0, j].tolist(),
                            at=16+int(r["waits"][0, j]), normal=normal, limit=reduced, failed=failed,
                            turn=turned, score=float(r["scores"][0, j])))
    return dict(choices=choices, choice=int(r["choice"][0]), weak=bool(r["weak"][0]),
                threshold=THRESHOLD, generated=bool(r["generated"][0]))


def decisions(models, tools, op, wall, d, gpu):
    a, b, score, changed = world51.first(op, d["first"], gpu, MARGIN)
    root = opening(op)
    def read(start):
        return lab.advance(root, wall, world51.push(start, torch.zeros(1, dtype=torch.long), 0), 16)
    ids = d["c1"][:, :2]
    pair = plan.gather(d["planned"], ids)
    when = plan.gather(d["at"], ids)-16
    before = world51.middle(read(a), pair, when, gpu, THRESHOLD)
    after = before
    if changed[0]:
        scene = read(b)
        pair, when = world51.recommend(models, tools, scene, gpu)
        after = world51.middle(scene, pair, when, gpu, THRESHOLD)
    for i, r in enumerate(before[:3]+after[2:]):
        info = dict(old=float(score[0, 0]), new=float(score[0, 1]), changed=bool(i >= 3 and changed[0]))
        yield a if i < 3 else b, info, r


@torch.no_grad()
def run_experiment(seed, world, goal, fault, *, gpu=None):
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    truth = torch.tensor([world])
    event = disturbance(1, seed, fault)
    models, tools = lab.interactive(), resources()
    d, logs = tree(models, tools, op, wall, truth, *event, gpu, detail=True, paired=False)
    nets, settings = previous.load()
    d.update(previous.select(d, previous.predict(d, previous.prior.load(), nets), settings))
    base = evaluate(d)[-1]
    f, m, t = int(d["first"][0]), int(base["mid"][0]), int(base["tail"][0, 0])
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None
    plays = []

    def add(log, action, start, details, names, reasons):
        entry = lab.describe43(log, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, log)[0])
        ok = bool(lab.evaluate_route(op, wall, log, truth)["strict"][0])
        for step, name, reason in zip(entry["steps"], names, reasons, strict=True):
            step.update(name=name, reason=reason)
        step = entry["steps"][1]
        feedback = dict(planned=action.tolist(), executed=step["action"], at=step["at"],
                        ratio=float(event[1][0]), angle=float(event[2][0]))
        entry.update(feedback=feedback, opening=start, plan=details, strict=ok)
        entry["reads"][0]["detail"] = reasons[0]
        plays.append(entry)

    add(logs[m][t], d["planned"][0, m], None, None, [NAMES[0][f], NAMES[1][m], NAMES[2][t]],
        ["沿用第 49 课学到的首推。", "第 50 课根据改道得失选择接手者。", "第 50 课按原先的混合训练规则纠偏。"])
    cache = {}
    for a, info, r in decisions(models, tools, op, wall, d, gpu):
        detail = describe(r)
        key = tuple(a[0].tolist()+r["action"][0].tolist()+r["wait"].tolist())
        if key not in cache:
            cache[key] = world51.execute(op, wall, a, r["action"], r["wait"], *event[1:], gpu)
        name = plan.NAMES[detail["choice"]]
        start = "预防首推" if info["changed"] else NAMES[0][f]
        reason = ("预演第二推失效，领先超过 0.37 才改变首推。" if len(plays) >= 4 else
                  "保持第 50 课的首推，单独检验后续规划。")
        add(cache[key], r["action"][0], info, detail, [start, name, "重新搜索"],
            [reason, "只比较出手前的假想结果。真实故障还没有发生。",
             "结合实际动作和相机观测重新估计挡板，再搜索最后一推。"])
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays)
