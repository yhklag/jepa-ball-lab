"""第50课。冻结首推，第二推收到执行回执后，重新生成第三推的候选。"""
import torch

from experiment import RUNS
from lesson46 import NAMES
from lesson50_report import evaluate
from lesson50_value import load, predict, prior, select, tail_choices
from lesson50_world import disturbance, lab, resources, tree

REPORT = RUNS / "lesson50.json"


def explain(group, stage, changed):
    if stage == 0:
        return "首推沿用第 49 课。此时还不知道第 16 帧会看到什么。"
    if stage == 1:
        return ("沿用第 49 课在第 16 帧的接手决定。", "指定旧控制器接手。", "指定新控制器接手。",
                "估计两条路线各自的最终表现，比较分差再决定是否改道。",
                "直接估计改道能救回和会改坏的机会，再考虑进球得失与门槛。")[min(group, 4)]
    if group < 5:
        return "按实际轨迹重新生成候选，沿用第 48 课的改道规则。"
    training = "只在正常轨迹上训练" if group == 5 else "在正常和受扰轨迹上混合训练"
    decision = "根据回执与新观察替换末推。" if changed else "保留原来的末推决定。"
    return f"纠偏网络{training}。{decision}"


@torch.no_grad()
def run_experiment(seed, world, goal, fault):
    (p, v, _), wall = lab.exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    event = disturbance(1, seed, fault)
    data, logs = tree(lab.interactive(), resources(), op, wall, torch.tensor([world]), *event,
                      detail=True, paired=False)
    nets, settings = load()
    pred = predict(data, prior.load(), nets)
    data.update(select(data, pred, settings))
    alt = lab.uniform(wall) if world == 4 else lab.frozen(wall) if world else None
    gain, loss, extra, missed = pred["delta"][0].tolist()
    keep, change = pred["actions"][0].tolist()
    a = int(data["first"][0])
    plays = []
    for i, result in enumerate(evaluate(data)):
        b, c = int(result["mid"][0]), int(result["tail"][0, 0])
        chosen = logs[b][c]
        entry = lab.describe43(chosen, op, alt, 3)
        if world == 4:
            entry["rejectsGrid"] = bool(lab.grid_check(op, wall, chosen)[0])
        entry["review"] = dict(base=int(pred["base"][0]), owner=int(data["owner"][0, i]),
                               keep=keep, change=change, gain=gain, loss=loss, hitDelta=extra-missed,
                               score=float(data["score"][0]), threshold=settings[1]["threshold"],
                               goal=settings[1]["goal"])
        entry["feedback"] = dict(planned=data["planned"][0, b].tolist(), executed=data["executed"][0, 0, b].tolist(),
                                 ratio=float(event[1][0]), angle=float(event[2][0]), at=int(data["at"][0, b]))
        changed = c != int(data["tail"][0, 0, b, 4])
        owner = entry["review"]["owner"]
        ends = tail_choices(data, pred, i)[0, 0]
        opposite = int(data["c1"][0, 1-owner])
        for stage, step in enumerate(entry["steps"]):
            routes = []
            names = list(NAMES[stage]) if stage else [NAMES[0][a]]
            # 同一第二推动作、不同接手者的对照多列为一条，原来的三项编号保持不变。
            if stage == 1 and opposite == b:
                names.append(NAMES[1][b])
            for j, name in enumerate(names):
                s = j if stage == 1 and j < 3 else b
                source = 1-owner if stage == 1 and (j == 3 or j == opposite != b) else owner
                t = j if stage == 2 else int(ends[s, source])
                r = logs[s][t]
                following = [NAMES[k][action] for k, action in enumerate((a, s, t)) if k > stage]
                ok = bool(data["strict"][0, 0, s, t])
                routes.append(dict(name=name, path=r["path"][0].tolist(), next=" → ".join(following),
                                   actual=.85*ok+.15*bool(r["hit"][0]), hitAt=int(r["hitAt"][0]),
                                   kind=int(r["kind"][0]), strict=ok))
            step.update(choice=(0, b, c)[stage], routes=routes, reason=explain(i, stage, changed))
        if keep == change:
            entry["review"]["change" if owner == entry["review"]["base"] else "keep"] = 3
        entry["reads"][0]["detail"] = entry["steps"][0]["reason"]
        plays.append(entry)
    return dict(seed=seed, world=world, goal=goal, fault=fault, at=0, past=lab.history(p, v)[0].tolist(),
                wall=lab.curves(wall[0]).tolist(), otherWall=lab.curves(alt[0]).tolist() if world else [],
                plays=plays)
