"""第68课。固定预算，复核实际选出的首选与被否决提议。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson64_eval as archive
import lesson65_eval as thresholds
import lesson66_eval as safety
import lesson67_eval as prior
import lesson68_value as value
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson68_value import POLICIES, decide

OLD, N = env.OLD, env.N
HISTORY = prior.TEST+prior.CHECK
TEST = (68101, 68102, 68103)
CHECK = (68201, 68202, 68203)
FIELDS = prior.FIELDS[:-1]+(
    "oldOpen", "searchWin", "searchLoss", "searchValue", "localPick", "fullPick", "firstPick",
    "proposal", "pairGain", "fixedValue", "saveProb", "spoilProb", "lossRisk", "guardValue",
    "priorProposal", "priorFinal")
TRAIN = tuple(lesson*1000+batch*100+i for lesson in (59, 60) for batch in (1, 2) for i in (1, 2, 3))
SCALE = (61101, 61102, 61103)
GUARD = (61201, 61202, 61203, 66101)
ADJUST = (66102, 66103)
CAL = (66201, 66202, 66203)
NETWORK = RUNS/"lesson68_value.json"
REPORT = RUNS/"lesson68.json"


def check_adjustment(model, adjust, settings):
    """事后检查保护估计器为什么回退到基准率。完全不参与排序和调参。"""
    x, y, _, _ = value.review_examples(model, adjust, settings)
    target = y[:, 0].double()
    raw, slopes = [], []
    for head in model["guard"]:
        score = value.estimate(dict(head, scale=1., offset=0.), x[:, None])[:, 0, 0].double()
        raw.append(score)
        u = score-score.mean()
        slopes.append(float((u*target).sum()/u.square().sum().clamp_min(1e-8)))
    calibrated = value.predict(model["guard"], x)[:, 0]
    return dict(n=len(x), saved=int(target.sum()), slopes=slopes,
                rawBrier=float((torch.stack(raw).mean(0)-target).square().mean()),
                brier=float((calibrated-target).square().mean()), distinct=len(calibrated.unique()))


def train(examples, net):
    batches = (TRAIN, SCALE, GUARD, ADJUST, CAL)
    groups = [env.join([examples[s] for s in seeds]) for seeds in batches]
    start = perf_counter()
    model = value.fit(*groups, net["calibration"])
    model.update(trainSeconds=perf_counter()-start, trainSeeds=TRAIN, scaleSeeds=SCALE, guardSeeds=GUARD,
                 adjustSeeds=ADJUST, calibrationSeeds=CAL)
    model["training"]["adjustment"] = check_adjustment(model, groups[3], net["calibration"])
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model

def diagnosis(d, normal, cap):
    mask = d["fault"] == 1
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    y = cap.gather(1, choice)
    local, full = value.prior.masks(d["diverse"], d["valid"])
    old, inside, extra, dead = value.prior.events(cap, local, full).unbind(1)
    expand = d["reopen"]
    scope = torch.where(expand[:, None], full, local)
    eligible = (cap & scope).sum(1)
    veto = ~old & (choice[:, 2] == 0) & y[:, 4]
    proposed = choice[:, 6] != 0
    wrong = proposed & ~old & ~y[:, 5] & (eligible > 0)
    unique = wrong & (eligible == 1)

    def count(flag):
        return int((mask & flag).sum())

    def delta(a, b):
        return dict(saved=count(~a & b), spoiled=count(a & ~b), picked=count(b))

    def route(i):
        won = y[:, i]
        r = delta(old, won)
        return dict(**r, changed=count(choice[:, i] != 0), net=r["saved"]-r["spoiled"],
                    inside=count(inside & won), extra=count(extra & won))

    def guard(i):
        denied = proposed & (choice[:, i] == 0)
        return dict(**delta(old, y[:, i]), proposed=count(proposed), veto=count(denied),
                    falseVeto=count(denied & ~old & y[:, 6]), protected=count(denied & old & ~y[:, 6]),
                    same=count(denied & (old == y[:, 6])))

    # 等量对照是事后试验。K来自实际决策；不能把故障标签或整批排序用于在线决策。
    rand = torch.zeros_like(expand)
    matched = torch.zeros_like(expand)
    generator = torch.Generator().manual_seed(68068)
    fixed_equal = torch.zeros_like(expand)
    expected = 0.
    expected_found = 0.
    for row in torch.arange(len(mask)).split(3*N):
        ids = row[mask[row]]
        k = int(expand[ids].sum())
        rand[ids[torch.randperm(len(ids), generator=generator)[:k]]] = True
        matched[ids[d["priority"][ids].argsort(descending=True, stable=True)[:k]]] = True
        # 在相同提议中按固定净分放行相同次数，控制保护力度差别。
        candidates = ids[proposed[ids]]
        quota = int((choice[ids, 8] != 0).sum())
        order = d["fixedValue"][candidates].argsort(descending=True, stable=True)
        fixed_equal[candidates[order[:quota]]] = True
        all_win = cap[ids, d["fullPick"][ids]]
        expected += float(y[ids, 3].sum())+k*float(all_win.sum()-y[ids, 3].sum())/len(ids)
        expected_found += k*float(extra[ids].sum())/len(ids)

    def equal(flag):
        picked = torch.where(flag, d["fullPick"], d["localPick"])
        won = cap[torch.arange(len(cap)), picked]
        return dict(**delta(y[:, 3], won), opened=count(flag), found=count(flag & extra))

    def change(a, b):
        return dict(**delta(y[:, a], y[:, b]), switched=count(choice[:, a] != choice[:, b]))

    same_count = torch.where(fixed_equal, y[:, 6], old)
    full_win = cap[torch.arange(len(cap)), d["fullPick"]]
    missed = extra & expand
    active = mask & proposed
    estimates = d["saveProb"][active]
    return dict(reviewed=len(estimates), distinctSave=len(estimates.unique()),
                meanSave=float(estimates.mean()) if len(estimates) else None,
                n=int(mask.sum()), first=count(old), possible=count(inside), extra=count(extra),
                dead=count(dead), available=count(~dead), opened=count(expand), found=count(missed),
                added=count(extra & y[:, 8]), priorExtra=count(extra & y[:, 2]), priorVeto=count(veto),
                restored=count(veto & y[:, 8]), overlap=count(veto & extra),
                vetoNormalLost=count(veto & normal[:, 0] & ~normal.gather(1, choice)[:, 4]),
                fullExtra=count(extra & full_win), proposedAgain=count(veto & y[:, 6]),
                restoredSame=count(veto & y[:, 8] & (choice[:, 8] == choice[:, 4])),
                equalApproval=dict(**delta(old, same_count), used=count(fixed_equal)),
                vetoNormalSaved=count(veto & ~normal[:, 0] & normal.gather(1, choice)[:, 4]),
                outside=dict(closed=count(extra & ~expand), idle=count(missed & ~proposed),
                             wrong=count(missed & proposed & ~y[:, 6]), veto=count(missed & y[:, 6] & ~y[:, 8])),
                matched=[equal(o) for o in (matched, rand, expand)],
                randomExpected=expected, randomFound=expected_found,
                pair=dict(wrong=count(wrong), corrected=count(wrong & y[:, 6]),
                          gained=count(~y[:, 5] & y[:, 6]), spoiled=count(y[:, 5] & ~y[:, 6]),
                          switched=count(choice[:, 5] != choice[:, 6]), unique=count(unique),
                          uniqueFixed=count(unique & y[:, 6])),
                guards=[guard(i) for i in (7, 8)], vsPrior=change(2, 8), vsFixed=change(7, 8),
                vsLocal=change(3, 5), routes=[route(i) for i in range(len(POLICIES))])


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
    detail = diagnosis(d, normal, cap)
    repair, creation, review = [], [], []
    keep = normal[:, 0]
    for i, j in enumerate(d["choice"].T):
        won = normal[n, j]
        fixed = bad & proof[n, j]
        allowed, used = d["counts"][:, i] == 9, j == 8
        feasible = triple[:, :8].any(1) | (allowed & triple[:, 8])
        repair.append(dict(normalWins=int(original.sum()), refuted=int(bad.sum()), repaired=int(fixed.sum()),
                           retained=int((fixed & won).sum()), reliable=int((bad & triple[n, j]).sum()),
                           possible=int((bad & feasible).sum()), allNinePossible=int((bad & triple.any(1)).sum())))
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
    assert torch.equal(r["choice"][:, [0, 1, 2, 4]], past("choice")[:, [0, 1, 8, 7]])
    for k in ("anchor", "state", "flat", "top5", "diverse"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert (info["extra"], info["priorExtra"], info["priorVeto"], info["overlap"]) == (45, 0, 16, 1)
    fields = FIELDS+("choice", "fault", "scores", "order", "state", "four_strict", "proof")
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
    if pause:
        row = rows[0]
        for item in (row["clean"], row["shock"], *row["byFault"]):
            item["top"][1:] = [None, None]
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


def benchmark(model, previous, visible, ref, opened, gpu, seed, ranked):
    """等同一批场景，取三次配对测量中增量居中的一轮。"""
    rows = []
    for _ in range(3):
        clock = dict(seed=seed, n=len(visible["pool"]))
        again = decide(model, previous, visible, ref, opened, gpu, clock)
        for key in again:
            assert torch.equal(again[key], ranked[key]), (seed, key)
        rows.append(clock)
    return dict(**sorted(rows, key=lambda x: x["total"])[1], repeats=rows)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    fields = ("n", "opened", "common", "prior", "layer", "base", "final", "infer", "search", "guard", "total")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(8)-score(2)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"] if t["total"] > 0 else None,
                          base=t["base"], final=t["final"]))
    return dict(**totals, train=model["trainSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :3], torch.tensor(ref[k])[:, 0, [0, 1, 8]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, scaleSeeds=SCALE, guardSeeds=GUARD, adjustSeeds=ADJUST, calibrationSeeds=CAL,
                oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second), training=model["training"],
                calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    earlier = ((archive.load_model(), thresholds.load_model()), safety.load_model())
    net = prior.load_model()
    previous = net, earlier
    clocks = []
    with closing(GPU()) as gpu:
        def prepare_scene(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ref = last.v58.decide(base, former, visible, prepare(refs, op, wall, visible, gpu))
            ref = last.decide(model60, visible, last.last.decide(model59, visible, ref, s, 2+int(i == 2)))
            return visible, ref, env.lab.opening(op, wall)

        examples = {}
        for lesson in (59, 60, 61, 66):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    old = prior.decide(net, earlier, visible, ref, opened, gpu)
                    torch.testing.assert_close(old["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    examples[s] = value.example(visible, old, torch.tensor(audit["four_strict"][row]), net)

        model = train(examples, net)

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            ranked = decide(model, previous, visible, ref, opened, gpu)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(benchmark(model, previous, visible, ref, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("纠正后被拦 · 50", 50, [25, 15]),
    ("审查救回 · 29", 29, [22, 19]),
    ("放行反而输 · 55", 55, [24, 7]),
    ("正确否决 · 22", 22, [26, 16]),
    ("重搜仍排错 · 48", 48, [24, 18]),
    ("未触发重搜 · 20", 20, [23, 10]),
    ("重搜没有改选 · 17", 17, [9, 11]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson68 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
