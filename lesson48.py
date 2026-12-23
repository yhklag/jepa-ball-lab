"""第48课。按实际前缀复盘计划来源、意图、切换证据和干预后的路线。"""
import torch

import lesson44 as last
from experiment import RUNS
from lesson46 import NAMES, frozen, tree
from lesson47_value import load as auditor
from lesson48_report import evaluate
from lesson48_value import load, predictions, run, visible

REPORT = RUNS / "lesson48.json"


def describe_plan(data, pred, trace, index, stage, group, settings):
    src = int(trace[stage]["source"][index][group])
    before = int(trace[stage]["before"][index][group]) if stage else src
    initial = int(trace[0]["source"][0, group])
    first = int(data["c0"][0, group])
    intent = ("近端试探，先找板位" if first == 0 else "沿边试探，放大速度差")
    options = data[f"c{stage}"][index]
    plan = dict(initial=initial, before=before, after=src, switched=before != src,
                old=int(options[0]), proposal=int(options[1]), intent=intent,
                evidence=0., signal="只有开场画面，还没看到推力的效果。",
                gain=None, delta=None, score=None, threshold=None)
    if not stage:
        return plan, ("沿用第45课的首推。" if group == 0 else "沿用第46课的首推。" if group == 1
                      else "沿用第47课的首推选择，为后续对照保留相同开场。")

    info = pred[stage-1]
    events = [f"五种解释之间的概率变化量为 {float(info['tv'][index]):.3f}"]
    if info["located"][index]:
        events.append("首次定位挡板")
    if info["hit"][index]:
        events.append("刚刚进球")
    plan.update(evidence=float(info["evidence"][index]), signal="，".join(events)+"。")
    if group <= 3:
        return plan, ("执行旧策略。", "执行新策略。", "按第47课的风险审查逐推选择。",
                      "坚持开场选定的控制器，它仍根据当前观察计算动作。")[group]
    decision = trace[stage]["details"][group]
    gain, delta = decision["diff"][index].tolist()
    plan.update(gain=gain, delta=delta, score=float(decision["score"][index]),
                threshold=float(decision["threshold"][index]))
    if plan["old"] == plan["proposal"]:
        reason = "两个控制器给出同一选项，保留当前计划。"
    elif group == 6 and plan["evidence"] < settings["evidence"]:
        reason = "新观察不足以触发改道，继续当前计划。"
    elif group == 4:
        reason = "从第47课的旧路保护分出发，再给当前计划保留一次兑现意图的机会。"
    elif plan["switched"]:
        reason = "预计更换后续方案的收益超过切换代价。"
    else:
        reason = "替代路线的预计收益不足，继续当前计划。"
    return plan, reason


@torch.no_grad()
def run_experiment(seed, world, goal):
    model, settings = load()
    (p, v, _), wall = last.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    data, logs = tree(last.interactive(), frozen(), op, wall, torch.tensor([world]),
                      policy=auditor(), detail=True)
    x = visible(data)
    pred = predictions(x, model)
    selected, trace = run(x, pred, settings, detail=True)
    data.update(selected)
    data["same"] = torch.zeros(1, 2, dtype=torch.bool)  # 互动单局不参与成对统计
    alt = last.uniform(wall) if world == 4 else last.frozen(wall) if world else None
    plays = []
    for i, result in enumerate(evaluate(data)):
        a, b, c = result["choice"][0].tolist()
        chosen = logs[a][b][c]
        entry = last.describe43(chosen, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(last.grid_check(op, wall, chosen)[0])
        for stage, step in enumerate(entry["steps"]):
            index = (0, *(a, b)[:stage])
            info, reason = describe_plan(data, pred, trace, index, stage, i, settings)
            routes = []
            for j, name in enumerate(NAMES[stage]):
                f = j if stage == 0 else a
                s = j if stage == 1 else int(data["c1"][0, f, i])
                t = j if stage == 2 else int(data["c2"][0, f, s, i])
                r = logs[f][s][t]
                following = [NAMES[k][action] for k, action in enumerate((f, s, t)) if k > stage]
                routes.append(dict(name=name, path=r["path"][0].tolist(),
                                   actual=float(result["alternatives"][stage][0, j]),
                                   next=" → ".join(following), hitAt=int(r["hitAt"][0]), kind=int(r["kind"][0]),
                                   strict=bool(data["strict"][0, f, s, t])))
            step.update(choice=(a, b, c)[stage], routes=routes, plan=info, reason=reason)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, at=0, past=last.history(p, v)[0].tolist(),
                wall=last.curves(wall[0]).tolist(), otherWall=last.curves(alt[0]).tolist() if world else [],
                plays=plays)
