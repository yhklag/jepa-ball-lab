"""第57课。封存分层判断与候选顺序，再逐方案执行和复核。"""
from contextlib import closing
import json

import torch

import lesson56_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_value import POLICIES, calibrate, classify, decide, factor, fit, net, prior, thresholds
from lesson57_world import CHECK, TEST, env, prepare

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = last.TEST+last.CHECK
NETWORK = RUNS/"lesson57_value.json"
REPORT = RUNS/"lesson57.json"
BASES = [0, 6, 7, 8, 9]


def references():
    return json.loads(last.NETWORK.read_text("utf8")), last.references()


def train(old, data, cal, evidence):
    model = fit(data, cal)
    base = factor(prior.predict(old, cal["x"])["boundary"])
    model["oldCut"] = thresholds(base, prior.state_of(cal["strict"]))
    best = calibrate(cal, decide(model, old, cal, evidence))
    model.update(selection=best, threshold=best["threshold"])
    active = decide(model, old, cal, evidence)["scores"][:, 8]
    protection = net.protect(cal, active)
    model.update(protection=protection, margin=protection["margin"], trainSeeds=TRAIN, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def diagnose(d):
    y = d["four_strict"]
    truth = prior.state_of(y)

    def table(prediction):
        return torch.bincount(3*truth+prediction, minlength=9).view(3, 3).tolist()

    boundary = dict(n=len(y), flat=table(d["flat"]), tree=table(d["state"]), tuned=table(d["tuned"]),
                    balanced=table(d["balanced"]), half=table(classify(d["stages"], (.5, .5))))
    normal, cap = y[:, :2].unbind(1)
    n = torch.arange(len(y))
    empty = truth == 2
    new = empty & cap[:, 8]
    anchor, proof = d["anchor"], d["proof"]
    original = normal[n, anchor]
    bad = original & ~proof[n, anchor]
    possible = (normal & proof & cap).any(1)
    repair, creation = [], []
    for i, chosen in enumerate(d["choice"].T):
        fixed = bad & proof[n, chosen]
        retained = fixed & normal[n, chosen]
        repair.append(dict(normalWins=int(original.sum()), refuted=int(bad.sum()), repaired=int(fixed.sum()),
                           retained=int(retained.sum()), reliable=int((retained & cap[n, chosen]).sum()),
                           possible=int((bad & possible).sum())))
        allow = d["counts"][:, i] == 9
        used = chosen == 8
        assert not (used & ~allow).any()
        creation.append(dict(empty=int(empty.sum()), expanded=int(allow.sum()), correct=int((allow & empty).sum()),
                             created=int((allow & new).sum()), used=int((used & new).sum()), selected=int(used.sum()),
                             fixedUsed=int((used & new & (d["counts"][:, 2] == 9)).sum())))
    return dict(boundary=boundary, repair=repair, creation=creation)


def replay(previous, r):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]

    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    for k in ("pool", "test"):
        torch.testing.assert_close(r[k], past(k), rtol=0., atol=1e-5)
    assert torch.equal(r["choice"][:, :5], past("choice")[:, BASES])
    assert torch.equal(r["anchor"], past("choice")[:, 1])
    d = dict(**r, four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    assert stats["boundary"]["flat"][1][1] == 0
    assert sum(stats["boundary"]["flat"][1]) == 185
    assert (stats["creation"][2]["created"], stats["creation"][2]["used"]) == (21, 3)
    assert (stats["repair"][2]["refuted"], stats["repair"][2]["reliable"]) == (279, 4)
    fields = ("choice", "counts", "state", "flat", "balanced", "tuned", "stages", "opponent", "anchor", "win", "loss", "net",
              "four_strict", "proof", "test", "ratios", "pool", "near", "caps", "same", "normal", "localFaults")
    return dict(**stats, seeds=HISTORY, audit={k: d[k].tolist() for k in fields})


def summary(w, d):
    rows = []
    pause = w == 4
    cap = d["fault"] == 1
    for i in range(len(POLICIES)):
        clean = last.count(d, i, 0, slice(None), pause)
        choice = d["choice"][:, i]
        common = None
        if pause:
            y = d["all_strict"][cap].all(1)
            old = y[:, :8].any(1)
            new = ~old & y[:, 8] & (d["counts"][cap, i] == 9)
            won = d["strict"][cap, :, i].all(1)
            common = dict(possible=int((old | new).sum()), picked=int(won.sum()),
                          created=int(new.sum()), used=int((new & won).sum()))
        rows.append(dict(clean=clean, shock=last.count(d, i, 1, d["fault"] != 0, pause),
                         byFault=[last.count(d, i, 1, d["fault"] == f, pause) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), loss45=clean["lost"], gain45=clean["gained"],
                         veto=int((choice != d["choice"][:, 8]).sum()) if i == 9 else 0,
                         added=int((choice[cap] == 8).sum()), common=common))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit", "state")
    if pause:
        keys += ("pool", "scores", "order", "counts", "flat", "balanced", "tuned", "stages", "net", "win", "loss",
                 "test", "opponent", "anchor", "same", "normal", "near", "caps", "ratios", "localFaults",
                 "all_strict", "all_hit",
                 "four_strict", "four_hit")
        if "proof" in d:
            keys += ("proof",)
    return dict(world=w, n=len(d["fault"]), rows=rows, audit={k: d[k].tolist() for k in keys})


def report(seeds, get):
    d = env.join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            detail = diagnose(g)
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], **detail)


def package(model, device, get):
    old = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(last.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(old[k][:, 0, :5], torch.tensor(ref[k])[:, 0, BASES])
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    return dict(policies=POLICIES, worlds=last.last.WORLDS, faults=last.last.FAULTS, device=device, n=N,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, margin=model["margin"],
                threshold=model["threshold"], oldCut=model["oldCut"], cut=model["cut"], legacy=summary(4, old), history=history,
                **report(TEST, get), confirm=report(CHECK, get))


def examples(team, controllers, s, gpu):
    d = last.examples(team, controllers, s, gpu)
    new = extra(team, controllers, *env.inputs(s, True), gpu)
    y = env.four(team, controllers, s, new["pool"], gpu)
    visible = {k: torch.cat([d[k], new[k]], 1) for k in ("x", "pool")}
    return dict(**visible, strict=torch.cat([d["strict"], y["strict"]], 2))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    old, refs = references()
    with closing(GPU()) as gpu:
        data = env.join([examples(models[i % len(models)], controllers, s, gpu) for i, s in enumerate(TRAIN)])
        cal, evidence = [], []
        for i, s in enumerate(CAL):
            d = examples(models[i], controllers, s, gpu)
            cal.append(d)
            evidence.append(prepare(refs, *env.inputs(s, True), d, gpu))
        model = train(old, data, env.join(cal), env.join(evidence))

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            if s in HISTORY:
                visible = {k: v[4*N:5*N] for k, v in visible.items()}
                op, wall = env.inputs(s, True)
            ranked = decide(model, old, visible, prepare(refs, op, wall, visible, gpu))
            if s in HISTORY:
                return ranked
            return last.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("成对比较选中唯一解", 20, [23, 10], 1),
        ("分清两类解，仍选错", 41, [24, 9], 1),
        ("三项都能过 · 正常", 45, [23, 24], 0),
        ("三项都能过 · 限幅", 45, [23, 24], 1),
        ("改坏原本的胜局", 11, [8, 7], 1),
        ("没让唯一解参选", 19, [8, 24], 1),
        ("修好故障却丢了正常", 7, [7, 9], 1),
        ("上课种子 43", 43, [26, 22], 1))]
    if demo is None:
        from lesson57 import interactive
        demo = interactive(20, 4, [23, 10], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
