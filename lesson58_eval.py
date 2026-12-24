"""第58课。训练、选拒绝门槛、封存计划和反事实判卷使用不同阶段的数据。"""
from contextlib import closing
import json

import torch

import lesson57_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson58_value import POLICIES, decide, fit, guard

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = last.TEST+last.CHECK
TEST = (58101, 58102, 58103)
CHECK = (58201, 58202, 58203)
NETWORK = RUNS/"lesson58_value.json"
REPORT = RUNS/"lesson58.json"


def references():
    return json.loads(last.NETWORK.read_text("utf8")), last.references()


def train(previous, data, cal, evidence):
    model = fit(data, cal)
    review = guard(decide(model, previous, cal, evidence), cal)
    model.update(margin=review["margin"], calibration=review, trainSeeds=TRAIN, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


FIELDS = ("pool", "counts", "flat", "stages", "win", "loss", "plainWin", "plainLoss", "gain", "drop",
          "test", "opponent", "anchor", "same", "normal", "caps", "ratios", "probs", "product", "joint",
          "members", "proposal", "deltas", "mean", "sd", "lower")


def diagnose(d):
    normal, cap = d["four_strict"][:, :2].unbind(1)
    proof = d["proof"]
    n = torch.arange(len(cap))
    anchor = d["anchor"]
    original = normal[n, anchor]
    bad = original & ~proof[n, anchor]
    triple = normal & proof & cap
    empty = ~cap[:, :8].any(1)
    new = empty & cap[:, 8]
    # 固定口径沿用第57课表中的第56课按需放行集合，不能随本课策略改变。
    fixed_set = new & (d["flat"] == 2)
    low = (d["probs"].sum(2)-2).clamp_min(0)
    high = d["probs"].amin(2)
    conflicts = (d["joint"] < low-1e-6) | (d["joint"] > high+1e-6)
    quality = dict(n=triple.numel(), positive=int(triple.sum()), conflicts=int(conflicts.sum()),
                   **{k: float((d[k].double()-triple.double()).square().mean()) for k in ("product", "joint")})
    repair, creation, review = [], [], []
    keep = normal[:, 0]
    proposed = normal[n, d["proposal"]]
    for i, j in enumerate(d["choice"].T):
        won = normal[n, j]
        fixed = bad & proof[n, j]
        repair.append(dict(normalWins=int(original.sum()), refuted=int(bad.sum()), repaired=int(fixed.sum()),
                           retained=int((fixed & won).sum()), reliable=int((bad & triple[n, j]).sum()),
                           possible=int((bad & triple.any(1)).sum())))
        allowed, used = d["counts"][:, i] == 9, j == 8
        assert not (used & ~allowed).any()
        creation.append(dict(empty=int(empty.sum()), expanded=int(allowed.sum()), correct=int((allowed & empty).sum()),
                             created=int((new & allowed).sum()), used=int((new & used).sum()), selected=int(used.sum()),
                             fixed=int(fixed_set.sum()), fixedUsed=int((fixed_set & used).sum())))
        veto = j != d["proposal"] if i in (8, 9) else torch.zeros_like(bad)
        review.append(dict(changed=int((j != 0).sum()), saved=int((~keep & won).sum()), spoiled=int((keep & ~won).sum()),
                           triple=int(triple[n, j].sum()), veto=int(veto.sum()), avoided=int((veto & keep & ~proposed).sum()),
                           missed=int((veto & ~keep & proposed).sum())))
    return dict(quality=quality, repair=repair, creation=creation, review=review)


def replay(previous, r):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]

    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    for k in ("pool", "test"):
        torch.testing.assert_close(r[k], past(k), rtol=0., atol=1e-5)
    assert torch.equal(r["choice"][:, [0, 2]], past("choice")[:, [0, 8]])
    for key in ("anchor", "state", "flat", "opponent"):
        assert torch.equal(r[key], past(key))
    d = dict(**r, four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    c = stats["creation"][2]
    assert (c["fixed"], c["fixedUsed"], stats["repair"][2]["reliable"]) == (30, 26, 8)
    fields = FIELDS+("choice", "state", "four_strict", "proof")
    return dict(**stats, seeds=HISTORY, audit={k: d[k].tolist() for k in fields})


def summary(w, d):
    rows = []
    pause = w == 4
    cap = d["fault"] == 1
    for i in range(len(POLICIES)):
        clean = last.last.count(d, i, 0, slice(None), pause)
        choice = d["choice"][:, i]
        common = None
        if pause:
            y = d["all_strict"][cap].all(1)
            old = y[:, :8].any(1)
            new = ~old & y[:, 8] & (d["counts"][cap, i] == 9)
            won = d["strict"][cap, :, i].all(1)
            common = dict(possible=int((old | new).sum()), picked=int(won.sum()),
                          created=int(new.sum()), used=int((new & won).sum()))
        rows.append(dict(clean=clean, shock=last.last.count(d, i, 1, d["fault"] != 0, pause),
                         byFault=[last.last.count(d, i, 1, d["fault"] == f, pause) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), loss45=clean["lost"], gain45=clean["gained"],
                         veto=int((choice != d["proposal"]).sum()) if i in (8, 9) else 0,
                         added=int((choice[cap] == 8).sum()), common=common))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit", "state")
    if pause:
        keys += FIELDS+("scores", "order", "all_strict", "all_hit", "four_strict", "four_hit")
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
        assert torch.equal(old[k][:, 0, [0, 2]], torch.tensor(ref[k])[:, 0, [0, 8]])
    legacy = summary(4, old)
    assert legacy["rows"][2]["loss45"] == 79
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, margin=model["margin"],
                legacy=legacy, history=history, **report(TEST, get), confirm=report(CHECK, get))


def examples(team, controllers, s, refs, gpu):
    d = last.examples(team, controllers, s, gpu)
    op, wall = env.inputs(s, True)
    # 训练保留候选相同的平局，与上课保持同一批样本。实际复核同一开场和同一故障。
    ev = last.prior.inspect(*refs, env.lab.opening(op, wall), d, gpu)
    proof = env.execute(team, controllers, op, wall, torch.full((N,), 4), d["pool"],
                        *ev["test"].unbind(1), gpu)["strict"]
    return dict(**d, proof=proof, test=ev["test"], normal=ev["normal"], same=ev["same"])


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    base57, (base56, refs) = references()
    previous = base57, base56
    with closing(GPU()) as gpu:
        data = env.join([examples(models[i % len(models)], controllers, s, refs, gpu) for i, s in enumerate(TRAIN)])
        cal, evidence = [], []
        for i, s in enumerate(CAL):
            d = examples(models[i], controllers, s, refs, gpu)
            cal.append(d)
            evidence.append(prepare(refs, *env.inputs(s, True), d, gpu))
        model = train(previous, data, env.join(cal), env.join(evidence))

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ranked = decide(model, previous, visible, prepare(refs, op, wall, visible, gpu))
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            return last.last.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("种子 58 · 门槛下方", 58, [24, 9], 1),
        ("种子 64 · 门槛上方", 64, [8, 21], 1),
        ("种子 11 · 保护旧计划", 11, [8, 7], 0),
        ("种子 20 · 上课唯一解", 20, [23, 10], 1),
        ("种子 45 · 原故障", 45, [23, 24], 1),
        ("种子 5 · 比较净收益", 5, [24, 11], 1),
        ("种子 40 · 是否改道", 40, [7, 22], 1))]
    if demo is None:
        from lesson58 import interactive
        demo = interactive(58, 4, [24, 9], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
