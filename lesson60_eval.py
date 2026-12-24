"""第60课。在同一开放池中分开统计名单覆盖、选择、修复与早期排除。"""
from contextlib import closing
import json

import torch

import lesson56_eval as grading
import lesson58_eval as v58
import lesson59_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson59_value import comparisons, utility
from lesson60_value import POLICIES, decide, fit, first_three, labels, shortlist

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = last.TEST+last.CHECK
TEST = (60101, 60102, 60103)
CHECK = (60201, 60202, 60203)
NETWORK = RUNS/"lesson60_value.json"
REPORT = RUNS/"lesson60.json"


def references():
    return json.loads(last.NETWORK.read_text("utf8")), last.references()


def train(data, cal, previous):
    model = fit(data, cal, previous)
    model.update(trainSeeds=TRAIN, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


FIELDS = ("pool", "counts", "flat", "stages", "test", "opponent", "anchor", "same", "normal", "caps",
          "ratios", "rank", "proposal", "plain", "diverse", "gains", "shortlist", "conditional", "focused",
          "estimates", "advantage", "top")


def pair_diagnosis(d, valid, normal, cap):
    y = labels(normal, d["proof"], cap)
    total = utility(normal, cap, d["proof"])
    a, b = torch.triu_indices(9, 9, offset=1)
    equal = valid[:, a] & valid[:, b] & (total[:, a] == total[:, b])
    different = equal & (y[:, a] != y[:, b]).any(2)
    reverse = equal & (normal[:, a] != normal[:, b]) & (cap[:, a] != cap[:, b])
    conditions = d["conditional"]

    def correct(i):
        scores = conditions[:, :, i]
        return int((reverse & torch.where(y[:, a, i], scores[:, a] > scores[:, b],
                                          scores[:, b] > scores[:, a])).sum())

    ties = dict(equal=int(equal.sum()), different=int(different.sum()), reverse=int(reverse.sum()),
                normal=correct(0), cap=correct(2))
    head = first_three(conditions.mean(2), d["shortlist"][:, 8])
    ranking = dict(pairs=[], base=[], conditional=[], focused=[], headPairs=[], headConditional=[], headFocused=[])
    for k, outcome in enumerate(y.unbind(2)):
        n, i, j = comparisons(outcome.float(), valid)
        front = head[n, i] & head[n, j]
        ranking["pairs"].append(len(n))
        ranking["headPairs"].append(int(front.sum()))
        ranking["base"].append(int((d["rank"][n, i] > d["rank"][n, j]).sum()))
        for key in ("conditional", "focused"):
            score = d[key][:, :, k]
            right = score[n, i] > score[n, j]
            ranking[key].append(int(right.sum()))
            ranking["head"+key.capitalize()].append(int((right & front).sum()))
    return ties, ranking


def diagnosis(d, normal, cap, bad, triple):
    # 同一批题固定分母，名单缩短不会让困难开场从有解分母消失。
    n = torch.arange(len(cap))
    official = d["fault"] == 1
    valid = torch.arange(9) < (8+(d["state"] == 2))[:, None]
    possible = official & (cap & valid).any(1)
    missing = possible & ~cap[:, 0] & ~cap[n, d["proposal"]]
    estimate = d["conditional"].mean(2)

    def counts(menu, choice):
        covered = (cap & menu).any(1)
        success = cap[n, choice]
        assert menu[n, choice].all() and not (menu & ~valid).any()
        return dict(covered=int((official & covered).sum()), picked=int((official & success).sum()),
                    found=int((missing & covered).sum()), saved=int((missing & success).sum()),
                    repairCover=int((bad & (triple & menu).any(1)).sum()))

    routes = [counts(menu, choice) for menu, choice in zip(d["shortlist"].unbind(1), d["choice"].T, strict=True)]
    coverage = []
    for k in (1, 2, 3, 5):
        row = dict(k=k)
        for key in ("plain", "diverse"):
            menu = shortlist(d[key], k)
            row[key] = counts(menu, estimate.masked_fill(~menu, -torch.inf).argmax(1))
        coverage.append(row)
    ties, ranking = pair_diagnosis(d, valid, normal, cap)
    return dict(available=int(possible.sum()), excluded=int(missing.sum()), n=int(official.sum()),
                repairAvailable=int((bad & (triple & valid).any(1)).sum()), routes=routes, coverage=coverage,
                ties=ties, ranking=ranking)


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
    detail = diagnosis(d, normal, cap, bad, triple)
    repair, creation, review = [], [], []
    keep = normal[:, 0]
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
        review.append(dict(changed=int((j != 0).sum()), saved=int((~keep & won).sum()), spoiled=int((keep & ~won).sum()),
                           triple=int(triple[n, j].sum())))
    return dict(diagnosis=detail, repair=repair, creation=creation, review=review)


def replay(previous, r):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]

    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    for k in ("pool", "test"):
        torch.testing.assert_close(r[k], past(k), rtol=0., atol=1e-5)
    assert torch.equal(r["choice"][:, :3], past("choice")[:, [0, 1, 10]])
    for key in ("anchor", "state", "flat", "opponent", "proposal"):
        assert torch.equal(r[key], past(key))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    assert stats["diagnosis"]["excluded"] == 74
    fields = FIELDS+("choice", "fault", "order", "state", "four_strict", "proof")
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
        assert torch.equal(old[k][:, 0, :3], torch.tensor(ref[k])[:, 0, [0, 1, 10]])
    legacy = summary(4, old)
    assert legacy["rows"][2]["loss45"] == 9
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, margin=model["margin"],
                calibration=model["calibration"],
                legacy=legacy, history=history, **report(TEST, get), confirm=report(CHECK, get))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (old, previous, refs) = references()
    with closing(GPU()) as gpu:
        def dataset(seeds):
            return env.join([last.examples(models[i % len(models)], controllers, s, previous, refs, gpu)
                             for i, s in enumerate(seeds)])

        model = train(dataset(TRAIN), dataset(CAL), model59)

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ref = v58.decide(old, previous, visible, prepare(refs, op, wall, visible, gpu))
            ranked = decide(model, visible, last.decide(model59, visible, ref, s, 2+int(i == 2)))
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            return grading.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("种子 52 · 第二个备选救回", 52, [7, 16], 1),
        ("种子 41 · 有解却没选中", 41, [24, 9], 1),
        ("种子 42 · 互补找回缺口", 42, [23, 25], 1),
        ("种子 28 · 顺排保住机会", 28, [9, 21], 1),
        ("种子 13 · 头部加权失手", 13, [23, 12], 1),
        ("种子 75 · 正常与限幅反转", 75, [23, 11], 1),
        ("种子 4 · 门槛错过机会", 4, [9, 22], 1),
        ("种子 8 · 门槛保住旧胜", 8, [8, 22], 0))]
    if demo is None:
        from lesson60 import interactive
        demo = interactive(52, 4, [7, 16], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
