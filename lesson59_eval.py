"""第59课。先冻结同局排序和改道名额，再对实际结果及反事实逐项判卷。"""
from contextlib import closing
import json

import torch

import lesson56_eval as grading
import lesson57_eval as experiments
import lesson58_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra, matched
from lesson57_world import env, prepare, probes
import lesson57_value as v57
from lesson59_value import POLICIES, decide, fit, challenge, comparisons, utility

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = last.TEST+last.CHECK
TEST = (59101, 59102, 59103)
CHECK = (59201, 59202, 59203)
NETWORK = RUNS/"lesson59_value.json"
REPORT = RUNS/"lesson59.json"


def references():
    base57, (base56, refs) = last.references()
    return json.loads(last.NETWORK.read_text("utf8")), (base57, base56), refs


def train(data, cal):
    model = fit(data, cal)
    model.update(trainSeeds=TRAIN, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


FIELDS = ("pool", "counts", "flat", "stages", "bestGain", "bestDrop", "gain", "drop",
          "test", "opponent", "anchor", "same", "normal", "caps", "ratios", "point", "rank", "positions", "seats",
          "members", "proposal", "deltas", "mean", "sd", "lower")


def budget(d, outcomes):
    """停顿开场全部重放。每128行分别无放回抽样，不等同只抽到限幅的正式子集。"""
    n = torch.arange(len(outcomes))
    base = outcomes[:, 0].float()
    delta = outcomes[n, d["proposal"]].float()-base
    totals = base.sum(0)
    results = []
    random = torch.rand(1000, len(n)//N, N, generator=torch.Generator().manual_seed(5907))
    order = random.argsort(2).argsort(2).flatten(1)+1
    for seats in (d["seats"], torch.full_like(n, 8), torch.full_like(n, 16)):
        mask = d["positions"][:, 1:] <= seats[:, None]
        sample = (order <= seats).float() @ delta + totals
        a, b = (mask.T.float() @ delta + totals).long().tolist()
        fields = ("normal", "cap", "reliable")
        results.append(dict(k=int(mask[:, 0].sum()), mean=dict(zip(fields, a)), lower=dict(zip(fields, b)),
                            random=dict(zip(fields, [round(t, 2) for t in sample.double().mean(0).tolist()]))))
    return results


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
    allowed = d["state"] == 2
    y = utility(normal, cap, proof)
    a, b, c = comparisons(y, torch.arange(9) < 8+allowed[:, None])
    ranking = dict(pairs=len(a), **{k: int((d[k][a, b] > d[k][a, c]).sum()) for k in ("point", "rank")})
    trials = budget(d, torch.stack([normal, cap, bad[:, None] & triple], 2))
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
        veto = j != d["proposal"] if i >= 7 else torch.zeros_like(bad)
        review.append(dict(changed=int((j != 0).sum()), saved=int((~keep & won).sum()), spoiled=int((keep & ~won).sum()),
                           triple=int(triple[n, j].sum()), veto=int(veto.sum()), avoided=int((veto & keep & ~proposed).sum()),
                           missed=int((veto & ~keep & proposed).sum())))
    return dict(challenge=challenge(cap, d["opponent"], d["state"] == 2), ranking=ranking, budget=trials,
                 repair=repair, creation=creation, review=review)


def replay(previous, r):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]

    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    for k in ("pool", "test"):
        torch.testing.assert_close(r[k], past(k), rtol=0., atol=1e-5)
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 9, 4]])
    for key in ("anchor", "state", "flat", "opponent"):
        assert torch.equal(r[key], past(key))
    d = dict(**r, four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    audit = stats["repair"][2]
    assert (stats["review"][2]["changed"], audit["reliable"], audit["refuted"]) == (14, 7, 282)
    fields = FIELDS+("choice", "state", "four_strict", "proof")
    return dict(**stats, seeds=HISTORY, audit={k: d[k].tolist() for k in fields})


def summary(w, d):
    rows = []
    pause = w == 4
    cap = d["fault"] == 1
    for i in range(len(POLICIES)):
        clean = grading.count(d, i, 0, slice(None), pause)
        choice = d["choice"][:, i]
        common = None
        if pause:
            y = d["all_strict"][cap].all(1)
            old = y[:, :8].any(1)
            new = ~old & y[:, 8] & (d["counts"][cap, i] == 9)
            won = d["strict"][cap, :, i].all(1)
            common = dict(possible=int((old | new).sum()), picked=int(won.sum()),
                          created=int(new.sum()), used=int((new & won).sum()))
        rows.append(dict(clean=clean, shock=grading.count(d, i, 1, d["fault"] != 0, pause),
                         byFault=[grading.count(d, i, 1, d["fault"] == f, pause) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), loss45=clean["lost"], gain45=clean["gained"],
                         veto=int((choice != d["proposal"]).sum()) if i >= 7 else 0,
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
        assert torch.equal(old[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 9, 4]])
    legacy = summary(4, old)
    assert legacy["rows"][2]["loss45"] == 0
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, margin=model["margin"],
                training=model["training"], validation=model["validation"],
                legacy=legacy, history=history, **report(TEST, get), confirm=report(CHECK, get))


def examples(team, controllers, s, previous, refs, gpu):
    d = experiments.examples(team, controllers, s, gpu)
    op, wall = env.inputs(s, True)
    opened = env.lab.opening(op, wall)
    evidence = v57.prior.inspect(*refs, opened, d, gpu)
    proof = env.execute(team, controllers, op, wall, torch.full((N,), 4), d["pool"],
                        *evidence["test"].unbind(1), gpu)["strict"]
    ratios = probes(d["x"], evidence["test"])[1]
    caps = torch.stack([matched(opened, d["pool"], torch.stack([r, torch.zeros_like(r)], 1), gpu)
                        for r in ratios.T], 2)
    first, old = previous
    initial = .45*evidence["robust"]+.55*v57.prior.predict(old, d["x"])["joint"]
    opponent = v57.validate(initial, evidence, caps)[:, :8].argmax(1)
    allowed = v57.classify(v57.parts(first, d["x"]), first["cut"]) == 2
    return dict(**d, caps=caps, opponent=opponent, allowed=allowed, proof=proof,
                normal=evidence["normal"], same=evidence["same"], test=evidence["test"])


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    old, previous, refs = references()
    with closing(GPU()) as gpu:
        def dataset(seeds):
            return env.join([examples(models[i % len(models)], controllers, s, previous, refs, gpu)
                             for i, s in enumerate(seeds)])

        model = train(dataset(TRAIN), dataset(CAL))

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ref = last.decide(old, previous, visible, prepare(refs, op, wall, visible, gpu))
            ranked = decide(model, visible, ref, s, 2+int(i == 2))
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            return grading.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("种子 75 · 分歧组抢到名额", 75, [23, 11], 1),
        ("种子 48 · 均值入选", 48, [24, 18], 1),
        ("种子 58 · 在线组挽回", 58, [24, 9], 1),
        ("种子 64 · 在线组失手", 64, [8, 21], 1),
        ("种子 50 · 排序改对", 50, [25, 15], 1),
        ("种子 26 · 首选对手", 26, [9, 10], 1),
        ("种子 52 · 高分也会错", 52, [7, 16], 1),
        ("种子 171 · 一致改道", 171, [23, 13], 1))]
    if demo is None:
        from lesson59 import interactive
        demo = interactive(75, 4, [23, 11], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
