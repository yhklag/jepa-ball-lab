"""第54课。按开场隔离训练、校准与两批考试，预先锁定选择，再用真实故障判卷。"""
from contextlib import closing
import json

import torch

from lesson54 import NETWORK, PREVIOUS, REPORT, run_experiment
from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson50_world import FAULTS
from lesson51_report import _counts
from lesson54_value import POLICIES, POOLS, decide, fit, predict
from lesson54_world import (N, TRAIN, CAL, OLD, TEST, CHECK, disturbance, execute, four,
                            frozen, inputs, join, observe, prev)


def reversals(clean, fault, normal_prob, fault_prob):
    """正常时只有 i 过关，受扰后只有 j 过关。必须同时认对两个方向。"""
    pairs = (clean & ~fault)[:, :, None] & (fault & ~clean)[:, None, :]
    n, i, j = pairs.nonzero(as_tuple=True)
    right = (normal_prob[n, i] > normal_prob[n, j]) & (fault_prob[n, i] < fault_prob[n, j])
    # 把不反转的可比对也放回分母，检查条件模型是否把原本正确的名次改坏了。
    same = (clean & fault)[:, :, None] & (~clean & ~fault)[:, None, :]
    m, a, b = same.nonzero(as_tuple=True)
    correct = normal_prob[m, a] > normal_prob[m, b]
    kept = correct & (fault_prob[m, a] > fault_prob[m, b])
    return dict(reversed=len(n), recovered=int(right.sum()), openings=int(pairs.any((1, 2)).sum()),
                stable=len(m), normalOnly=int(correct.sum()), bothCorrect=int(kept.sum()+right.sum()))


def train(get):
    train_data, cal = [join([get(i, s) for i, s in enumerate(seeds)]) for seeds in (TRAIN, CAL)]
    model = fit(train_data, cal)
    faults = torch.cat([disturbance(N, s)[0] for s in TRAIN])
    y = train_data["strict"]
    a, b = y[:, 0], y[torch.arange(len(y)), faults]
    p = predict(model, train_data["x"])["values"].transpose(1, 2)
    replay = reversals(a, b, p[:, 0], p[torch.arange(len(y)), faults])
    model.update(trainSeeds=TRAIN, calibrationSeeds=CAL, reversedPairs=replay["reversed"],
                 reversedOpenings=replay["openings"], recoveredPairs=replay["recovered"])
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def rank(model, previous, d):
    p = decide(model, previous, d["x"])
    return dict(pool=d["pool"], choice=p["order"][:, :, 0], **p)


@torch.no_grad()
def grade(models, controllers, s, r, gpu, *, pause_results=None):
    """停顿题候选全部执行，非停顿题只重放各组实际选中路线。"""
    width = r["pool"].size(1)
    history = s in OLD
    op, wall = inputs(s, history)
    scene = torch.full((N,), 4) if history else torch.arange(len(wall))//N
    truth = torch.where(scene == 5, torch.where(wall[:, 3] > 0, 2, 1), scene)
    f, ratio, angle = disturbance(N, s, 0 if history else None)
    result = dict(scene=scene, fault=f.repeat(len(scene)//N), truth=truth, **r)
    pause = scene == 4
    if history:
        y = execute(models, controllers, op, wall, truth, r["pool"], ratio, angle, gpu)
        y = {k: v[:, None].expand(-1, 4, -1) for k, v in y.items()}
    elif pause_results is not None:
        y = pause_results
        assert y["strict"].shape == (N, 4, width)
    else:
        y = four(models, controllers, s, r["pool"][pause], gpu)
    choice = r["choice"]
    selected = torch.zeros(len(scene), width, dtype=torch.bool).scatter_(1, choice, True)
    i, j = (selected & ~pause[:, None]).nonzero(as_tuple=True)
    other = []
    if len(i):
        for low, turn in [(torch.ones(N), torch.zeros(N)), (ratio, angle)]:
            other.append(execute(models, controllers, tuple(z[i] for z in op), wall[i], truth[i],
                                 r["pool"][i, j, None], low[i % N], turn[i % N], gpu))
    for name, all_values in y.items():
        picked = all_values.new_zeros((len(scene), 2, width))
        picked[pause, 0] = all_values[:, 0]
        picked[pause, 1] = all_values[torch.arange(N), f]
        for br, data in enumerate(other):
            picked[i, br, j] = data[name][:, 0]
        result[name] = picked.gather(2, choice[:, None].expand(-1, 2, -1))
        if name != "kind":
            result["all_"+name] = picked
            by_mode = all_values.new_zeros((len(scene), 4, width))
            by_mode[pause] = all_values
            result["four_"+name] = by_mode
    return result


def counts(d, i, branch, mask, pause):
    row = _counts(d, i, branch, mask)
    if pause:
        actual = d["all_strict"][mask, branch]
        order = d["order"][mask, i, :len(POOLS[i])]
        ranked = actual.gather(1, order)
        top = ranked[:, :3].sum(0).tolist()
        assert top[0] == row["strict"]
        row.update(top=top, available=int(ranked.any(1).sum()), picked=top[0])
    return row


def shared(d, i):
    # 只使用正式分派给限幅的128局。每组只统计自己能使用的指令。
    cap = d["fault"] == 1
    clean, limited = d["all_strict"][cap].unbind(1)
    both = clean & limited
    possible = both[:, list(POOLS[i])].any(1)
    created = possible & ~both[:, :7].any(1)
    choice = d["choice"][cap, i]
    picked = both[torch.arange(len(choice)), choice]
    return dict(possible=int(possible.sum()), picked=int(picked.sum()), created=int(created.sum()),
                used=int((created & picked).sum()))


def summary(w, d):
    rows = []
    for i in range(len(POLICIES)):
        clean = counts(d, i, 0, slice(None), w == 4)
        choice = d["choice"][:, i]
        rows.append(dict(clean=clean, shock=counts(d, i, 1, d["fault"] != 0, w == 4),
                         byFault=[counts(d, i, 1, d["fault"] == f, w == 4) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), gain45=clean["gained"], loss45=clean["lost"],
                         veto=int((choice != d["choice"][:, 6]).sum()) if i == 7 else 0,
                         common=shared(d, i) if w == 4 else None,
                         added=int(((choice >= 7) & (d["fault"] == 1)).sum())))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit")
    if w == 4:
        keys += ("all_strict", "all_hit", "order", "scores", "pool", "values", "goals", "mixed",
                 "pooled", "mean", "robust", "four_strict", "four_hit")
    return dict(world=w, rows=rows, n=len(d["fault"]), audit={k: d[k].tolist() for k in keys})


def evidence(d):
    # 诊断另用每局所有四种反事实执行，不扩大正式限幅恢复率的分母。
    mixed = d["mixed"][:, :7].double()
    pred = d["values"][:, :7].double()
    labels = d["four_strict"][:, :, :7]
    clean = labels[:, 0]
    checks = []
    for f, y in enumerate(labels.unbind(1)):
        checks.append(dict(mixed=float((mixed-y.double()).square().mean()),
                           conditional=float((pred[:, :, f]-y.double()).square().mean()),
                           **reversals(clean, y, pred[:, :, 0], pred[:, :, f])))
    return checks


def report(seeds, get):
    d = join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            checks = evidence(g)
            u, v = g["all_strict"][:, :, :7].unbind(1)
            p = g["values"][:, :7].transpose(1, 2)
            paired = reversals(u, v, p[:, 0], p[torch.arange(len(p)), g["fault"]])
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], calibration=checks, paired=paired)


def package(model, device, get):
    old = join([get(i, s) for i, s in enumerate(OLD)])
    expected = json.loads((REPORT.parent/"lesson53.json").read_text("utf8"))["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        for new, ref in [(0, 0), (1, 5)]:
            assert torch.equal(old[k][:, 0, new], torch.tensor(expected[k])[:, 0, ref])
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, device=device, n=N,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, margin=model["margin"],
                trainingPairs=model["reversedPairs"], trainingRecovered=model["recoveredPairs"],
                legacy=summary(4, old), **report(TEST, get), confirm=report(CHECK, get))


def evaluate():
    models, controllers = teams(), frozen()
    previous = json.loads(PREVIOUS.read_text("utf8"))
    with closing(GPU()) as gpu:
        def examples(i, s):
            d = prev.forecasts(models[i % 3], controllers, *inputs(s, True), gpu)
            y = four(models[i % 3], controllers, s, d["pool"], gpu)
            return dict(x=d["x"], **y)

        model = train(examples)

        def run(i, s):
            visible = observe(models[i], controllers, s, gpu)
            return grade(models[i], controllers, s, rank(model, previous, visible), gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("两条路的取舍", 50, [25, 15], 1),
        ("种子 75 · 正常", 75, [23, 11], 0),
        ("种子 75 · 限幅", 75, [23, 11], 1),
        ("新方案的风险", 111, [23, 25], 1),
        ("变更权重", 39, [9, 19], 1),
        ("同样多一条", 183, [9, 23], 1))]
    if demo is None:
        demo = run_experiment(171, 4, [23, 13], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
