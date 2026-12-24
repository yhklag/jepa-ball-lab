"""第56课。视觉输入、联合估值、审查、封存方案、执行和判卷。"""
from contextlib import closing
import json

import torch

import lesson55_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson55_value import protect
from lesson56_value import POLICIES, decide, fit, inspect, state_of
from lesson56_world import CHECK, IDS, TEST, combine, env, extra

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = last.TEST+last.CHECK
NETWORK = RUNS/"lesson56_value.json"
REPORT = RUNS/"lesson56.json"


def references():
    return tuple(json.loads(p.read_text("utf8")) for p in (last.NETWORK, last.base.NETWORK))


def prepared(refs, op, wall, d, gpu):
    if ((d["pool"][:, -1:]-d["pool"][:, :-1]).abs().amax(-1) < 1e-5).any():
        raise ValueError("新指令与现有候选重复")
    return inspect(*refs, env.lab.opening(op, wall), d, gpu)


def train(data, cal, expanded, evidence):
    model = fit(data, cal)
    active = decide(model, expanded, evidence)["scores"][:, 7]
    best = protect(expanded, active)
    frequency = state_of(cal["strict"]).bincount(minlength=3)
    model.update(margin=best["margin"], protection=best, trainSeeds=TRAIN, calibrationSeeds=CAL,
                 calibrationCounts=frequency.tolist())
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def press(team, controllers, s, ranked, gpu):
    """正式判卷之外，按同一故障逐候选执行。不给决策器回传结果。"""
    op, wall = env.inputs(s, True)
    take = slice(None) if s in HISTORY else slice(4*N, 5*N)
    ratio, angle = ranked["test"][take].unbind(1)
    return env.execute(team, controllers, op, wall, torch.full((N,), 4),
                       ranked["pool"][take], ratio, angle, gpu)["strict"]


def history_trial(team, controllers, s, r, gpu):
    op, wall = env.inputs(s, True)
    normal = env.execute(team, controllers, op, wall, torch.full((N,), 4), r["pool"][:, -1:],
                         torch.ones(N), torch.zeros(N), gpu)["strict"]
    return dict(choice=r["choice"], pool=r["pool"], test=r["test"], implied=r["implied"],
                joint=r["joint"][:, :8], net=r["net"][:, :8],
                extraNormal=normal, proof=press(team, controllers, s, r, gpu))


def exam(team, controllers, s, r, gpu, first=None):
    if s in OLD:
        return last.base.grade(team, controllers, s, r, gpu)
    pause = r["pool"][4*N:5*N]
    if first is None:
        first = env.four(team, controllers, s, pause[:, :8], gpu)
    new = env.four(team, controllers, s, pause[:, 8:], gpu)
    y = {key: torch.cat([first[key], new[key]], 2) for key in first}
    result = last.base.grade(team, controllers, s, r, gpu, pause_results=y)
    proof = torch.zeros(len(r["pool"]), 9, dtype=torch.bool)
    proof[4*N:5*N] = press(team, controllers, s, r, gpu)
    return dict(**result, proof=proof)


def outside(p):
    return int(((p < 0) | (p > 1)).sum())


def consistency(d):
    table = d["four"][:, :8].double()
    p = d["joint"][:, :8].double()
    true = d["four_strict"][:, :2, :8].all(1).double()
    same = table[..., 0]+table[..., 1]
    implied = p[:, :1]+d["net"][:, :8].double()
    err = torch.stack([(table.sum(-1)-1).abs().max(), (same-p[:, :1]).abs().max(), (implied-p).abs().max()])
    return dict(n=p.numel(), oldOutside=outside(d["implied"]), outside=outside(implied),
                maxError=float(err.max()), oldBrier=float((d["oldJoint"].double()-true).square().mean()),
                brier=float((p-true).square().mean()), marginalError=float((same-p[:, :1]).abs().max()))


def repair(choice, normal, proof):
    """统一分母。每局都固定第55课初选及其最弱故障。"""
    a, b = normal.gather(1, choice), proof.gather(1, choice)
    refuted = a[:, 1] & ~b[:, 1]
    rows = []
    for i in range(choice.size(1)):
        fixed = refuted & b[:, i]
        rows.append(dict(normalWins=int(a[:, 1].sum()), refuted=int(refuted.sum()),
                         repaired=int(fixed.sum()), retained=int((fixed & a[:, i]).sum()),
                         allNineAvailable=int((refuted & proof.any(1)).sum()),
                         allNineViable=int((refuted & (normal & proof).any(1)).sum())))
    return rows


def replay(previous, d):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]
    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    torch.testing.assert_close(d["pool"][:, :8], past("pool"), rtol=0., atol=1e-5)
    assert torch.equal(d["choice"][:, :4], past("choice")[:, [0, 4, 6, 7]])
    anchor = d["choice"][:, 1]
    torch.testing.assert_close(d["test"], past("stress")[torch.arange(len(anchor)), 1, anchor, :2])
    assert torch.equal(d["proof"].gather(1, d["choice"][:, 1:3]), past("challenged")[:, 1])
    normal = torch.cat([past("all_strict")[:, 0], d["extraNormal"]], 1)
    rows = repair(d["choice"], normal, d["proof"])
    old = outside(d["implied"])
    assert (old, rows[2]["refuted"], rows[2]["repaired"]) == (3251, 267, 9)
    updated = outside(d["joint"][:, :1]+d["net"])
    return dict(outside=old, newOutside=updated, refuted=rows[2]["refuted"], repaired=rows[2]["repaired"], rows=rows,
                audit={k: v.tolist() for k, v in dict(d, normal=normal).items()})


def boundary(d, frequency):
    y = d["four_strict"]
    truth = state_of(y)
    matrix = torch.bincount(3*truth+d["state"], minlength=9).view(3, 3)
    # 类别等权只作离线诊断，正式方案仍采用概率最大的类别。
    balanced = (d["boundary"]/torch.tensor(frequency).clamp_min(1)).argmax(1)
    control = torch.bincount(3*truth+balanced, minlength=9).view(3, 3)
    empty = truth == 2
    allowed = d["state"] == 2
    new = empty & y[:, 1, 8]
    return dict(matrix=matrix.tolist(), balanced=control.tolist(), expanded=int(allowed.sum()), possible=int(empty.sum()),
                created=int((new & allowed).sum()), used=int((new & (d["choice"][:, 7] == 8)).sum()),
                alwaysCreated=int(new.sum()), alwaysUsed=int((new & (d["choice"][:, 8] == 8)).sum()),
                correct=int(matrix.diagonal().sum()), n=len(y))


def count(d, i, branch, mask, pause):
    row = last.count(d, i, branch, mask, pause)
    if pause:
        y = d["all_strict"][mask, branch]
        row["available"] = int((y[:, :8].any(1) | ((d["counts"][mask, i] == 9) & y[:, 8])).sum())
    return row


def summary(w, d):
    rows = []
    pause = w == 4
    cap = d["fault"] == 1
    for i in range(len(POLICIES)):
        clean = count(d, i, 0, slice(None), pause)
        choice = d["choice"][:, i]
        common = None
        if pause:
            y = d["all_strict"][cap].all(1)
            old = y[:, :8].any(1)
            new = ~old & y[:, 8] & (d["counts"][cap, i] == 9)
            won = d["strict"][cap, :, i].all(1)
            common = dict(possible=int((old | new).sum()), picked=int(won.sum()),
                          created=int(new.sum()), used=int((new & won).sum()))
        rows.append(dict(clean=clean, shock=count(d, i, 1, d["fault"] != 0, pause),
                         byFault=[count(d, i, 1, d["fault"] == f, pause) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), loss45=clean["lost"], gain45=clean["gained"],
                         veto=int((choice != d["choice"][:, 7]).sum()) if i == 9 else 0,
                         added=int((choice[cap] == 8).sum()), common=common))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit", "state")
    if pause:
        keys += ("pool", "scores", "order", "counts", "four", "net", "joint", "oldJoint", "implied",
                 "test", "own", "same", "normal", "boundary", "all_strict", "all_hit",
                 "four_strict", "four_hit")
        if "proof" in d:
            keys += ("proof",)
    return dict(world=w, n=len(d["fault"]), rows=rows, audit={k: d[k].tolist() for k in keys})


def report(seeds, get, frequency):
    d = env.join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            checks = consistency(g)
            gate = boundary(g, frequency)
            fixes = repair(g["choice"], g["all_strict"][:, 0], g["proof"])
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], consistency=checks, repair=fixes, boundary=gate)


def package(model, device, get):
    old = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(last.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(old[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 4, 6, 7]])
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    return dict(policies=POLICIES, worlds=last.WORLDS, faults=last.FAULTS, device=device, n=N,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, margin=model["margin"],
                calibrationCounts=model["calibrationCounts"], legacy=summary(4, old), history=history,
                **report(TEST, get, model["calibrationCounts"]), confirm=report(CHECK, get, model["calibrationCounts"]))


def examples(team, controllers, s, gpu):
    """复用上课的两次分批方式，避免擦边碰撞受浮点舍入影响。"""
    op, wall = env.inputs(s, True)
    first = env.prev.forecasts(team, controllers, op, wall, gpu)

    def eighth(fields, trace, pool, card):
        return env.expand(fields, trace, pool, card)[:, [0, 8]]

    more = env.prev.forecasts(team, controllers, op, wall, gpu, expand=eighth)
    data = {k: torch.cat([first[k], more[k][:, 1:]], 1) for k in ("x", "pool")}
    outcomes = [env.four(team, controllers, s, pool, gpu)["strict"]
                for pool in (first["pool"], more["pool"][:, 1:])]
    return dict(**data, strict=torch.cat(outcomes, 2))


@torch.no_grad()
def evaluate():
    models, controllers, refs = teams(), env.frozen(), references()
    with closing(GPU()) as gpu:
        data = env.join([examples(models[i % len(models)], controllers, s, gpu) for i, s in enumerate(TRAIN)])
        cal, augmented, evidence = [], [], []
        for i, s in enumerate(CAL):
            team = models[i]
            d = examples(team, controllers, s, gpu)
            cal.append(d)
            op, wall = env.inputs(s, True)
            new = extra(team, controllers, op, wall, gpu)
            visible = {k: torch.cat([d[k], new[k]], 1) for k in ("x", "pool")}
            evidence.append(prepared(refs, op, wall, visible, gpu))
            y = env.four(team, controllers, s, new["pool"], gpu)
            augmented.append(dict(**visible, strict=torch.cat([d["strict"], y["strict"]], 2)))
        model = train(data, env.join(cal), env.join(augmented), env.join(evidence))

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            if s in HISTORY:
                original = {k: v[4*N:5*N] for k, v in original.items()}
                op, wall = env.inputs(s, True)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ranked = decide(model, visible, prepared(refs, op, wall, visible, gpu))
            if s in HISTORY:
                return history_trial(team, controllers, s, ranked, gpu)
            return exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("种子 45 · 正常", 45, [23, 24], 0),
        ("种子 45 · 限幅", 45, [23, 24], 1),
        ("修好故障却丢了正常", 7, [7, 9], 1),
        ("创造第一个共同解", 20, [23, 10], 1),
        ("错过扩充时机", 19, [8, 24], 1),
        ("创造了却没选中", 43, [26, 22], 1),
        ("回到 0 号", 48, [24, 18], 1),
        ("上课种子 119", 119, [6, 25], 1))]
    if demo is None:
        from lesson56 import interactive
        demo = interactive(45, 4, [23, 24], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
