"""第47课。用同一个开场逐步展示提议、风险、审查结论和事后换推。"""
import torch

import lesson44 as last
from experiment import RUNS
from lesson46 import NAMES, frozen, tree
from lesson47_report import evaluate
from lesson47_value import estimate, load, protection

REPORT = RUNS / "lesson47.json"


def review(data, index, stage, group, fee):
    c = data[f"c{stage}"][index]
    p = data[f"v{stage}"][index]
    gain, risk, hit, spread, score = estimate(p, stage, group)
    threshold = float(protection(risk, hit, fee)) if group == 5 else 0.
    return dict(old=int(c[0]), proposal=int(c[1]), change=bool(c[group] != c[0]),
                gain=float(gain), loss=float(risk), delta=float(hit), spread=float(spread),
                values=(p[:, 0]-p[:, 1]).tolist(), score=float(score), threshold=threshold)


@torch.no_grad()
def run_experiment(seed, world, goal):
    reviewer = load()
    reasons = ("第45课的决定作为参照。", "直接执行第46课信用组的建议。",
               "由第一个网络独立预测改道的得失。", "五个网络取均值，降低单次训练造成的偏差。",
               "意见差异越大，越需要额外的预计收益。", "若改道可能丢掉旧证据或降低进球机会，还要多留一份余量。")
    (p, v, _), wall = last.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    data, logs = tree(last.interactive(), frozen(), op, wall, torch.tensor([world]),
                      policy=reviewer, detail=True)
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
            info = review(data, (0, *(a, b)[:stage]), stage, i, reviewer.fee)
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
            reason = "两种策略选了同一候选，无需改道。" if info["old"] == info["proposal"] else reasons[i]
            step.update(choice=(a, b, c)[stage], routes=routes, review=info, reason=reason)
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, at=0, past=last.history(p, v)[0].tolist(),
                wall=last.curves(wall[0]).tolist(), otherWall=last.curves(alt[0]).tolist() if world else [],
                plays=plays)
