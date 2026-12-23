"""第49课。只换一推，决策时隐藏裁判与其余分支的结果。"""
import torch

import lesson44 as last
from experiment import RUNS
from lesson46 import NAMES, frozen, tree
from lesson47_value import load as auditor
from lesson48_value import load as controller
from lesson49_report import evaluate, options
from lesson49_value import assemble, freeze, load, predict, scores, select

REPORT = RUNS / "lesson49.json"


def explain(group, stage, first, info):
    if stage:
        if group == 0:
            return "按第45课策略用当前观察选动作。"
        return "第16帧和第48帧沿用第48课的观察与改道规则。近端先交给旧策略，擦边先交给新策略。"
    if group == 0:
        return "第45课按原方式选择三推。预测表采用本课后续规则，仅供参考。"
    if group == 1:
        return "复现第48课的开场，后两推仍可根据新观察切换。"
    if group in (2, 3):
        return "固定第一推看结果，后两推仍然观察和决策。"
    if group == 4:
        return "比较两条路线预计的最终表现，同时考虑进球和改坏旧胜局的风险。"
    if group == 5:
        return "在长期分上，额外奖励能留下至少两种可行第二推的首推。"
    if not info["uncertain"]:
        return "两个长期分的差距较大，按保护分选择，不再加纠错奖励。"
    if first != int(info["protected"][0].argmax()):
        return "把握不足。加入走通两种第二推的奖励后，首推选择发生了改变。"
    return "把握不足。考虑纠错能力后，原先保护分领先的首推仍然领先。"


@torch.no_grad()
def run_experiment(seed, world, goal):
    nets, settings = load()
    (p, v, _), wall = last.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    data, logs = tree(last.interactive(), frozen(), op, wall, torch.tensor([world]),
                      policy=auditor(), detail=True, track_options=True)
    pred = predict(nets, data["x0"])
    info = scores(pred, settings)
    data = assemble(data, freeze(data, controller()), select(info))
    data["same"] = torch.zeros(1, 2, dtype=torch.bool)
    opening = {key: info[key][0].item() for key in ("gap", "spread", "limit", "uncertain")}
    alt = last.uniform(wall) if world == 4 else last.frozen(wall) if world else None
    plays = []
    for i, result in enumerate(evaluate(data)):
        a, b, c = result["choice"][0].tolist()
        chosen = logs[a][b][c]
        entry = last.describe43(chosen, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(last.grid_check(op, wall, chosen)[0])
        viable, robust = options(dict(data, c2=data["c2"][..., i:i+1]))
        for stage, step in enumerate(entry["steps"]):
            routes = []
            for j, name in enumerate(NAMES[stage]):
                f = j if stage == 0 else a
                s = j if stage == 1 else int(data["c1"][0, f, i])
                t = j if stage == 2 else int(data["c2"][0, f, s, i])
                r = logs[f][s][t]
                following = [NAMES[k][action] for k, action in enumerate((f, s, t)) if k > stage]
                route = dict(name=name, path=r["path"][0].tolist(), next=" → ".join(following),
                             actual=float(result["alternatives"][stage][0, j]),
                             hitAt=int(r["hitAt"][0]), kind=int(r["kind"][0]),
                             strict=bool(data["strict"][0, f, s, t]))
                if stage == 0:
                    fields = ("passProb", "goalProb", "optionProb", "repairProb", "risk")
                    route.update(zip(fields, pred[0, :, f].mean(0).tolist(), strict=True))
                    route.update({k: float(info[k][0, f]) for k in ("value", "protected", "score")})
                    route.update(viable=int(viable[0, f]), robust=int(robust[0, f]),
                                 available=bool(data["strict"][0, f, s].any()))
                routes.append(route)
            step.update(choice=(a, b, c)[stage], routes=routes, reason=explain(i, stage, a, info))
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, at=0, past=last.history(p, v)[0].tolist(),
                wall=last.curves(wall[0]).tolist(), otherWall=last.curves(alt[0]).tolist() if world else [],
                opening=opening, plays=plays)
