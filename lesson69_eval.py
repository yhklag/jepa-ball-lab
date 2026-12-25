"""第69课。直接学习审查后的重搜收益，比较单次和重复执行监督。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson64_eval as archive
import lesson65_eval as thresholds
import lesson66_eval as safety
import lesson67_eval as earlier_eval
import lesson68_eval as prior
import lesson69_value as value
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson69_value import POLICIES, decide

OLD, N = env.OLD, env.N
HISTORY = prior.TEST+prior.CHECK
TEST = (69101, 69102, 69103)
CHECK = (69201, 69202, 69203)
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "diverse", "valid", "fail", "keep", "chance", "outside", "dead",
          "priority", "reopen", "localWin", "localSolo", "fullWin", "fullSolo", "fullStress",
          "oldOpen", "oldProposal", "oldSearch", "oldSave", "oldValue", "searchWin", "searchLoss",
          "searchValue", "initialValue", "localFirst", "fullFirst", "priorFirst", "firstPick",
          "localProposal", "fullProposal", "priorProposal", "proposal", "localPick", "fullPick",
          "singleSave", "singleSpoil", "multiSave", "multiSpoil", "priorValue", "singleValue",
          "multiValue", "saveProb", "spoilProb", "lossRisk", "guardValue")
TRAIN = (61101, 61102, 61103, 61201, 61202, 61203)
SCALE = (66101, 66102, 66103)
CAL = (66201, 66202, 66203)
SEARCH = (67101, 67102, 67103, 67201)
TUNE = (67202, 67203)
NETWORK = RUNS/"lesson69_value.json"
REPORT = RUNS/"lesson69.json"


def train(examples):
    batches = (TRAIN, SCALE, CAL, SEARCH, TUNE)
    groups = [env.join([examples[s] for s in seeds]) for seeds in batches]
    start = perf_counter()
    model = value.fit(*groups)
    model["training"]["seconds"] = perf_counter()-start
    model.update(trainSeconds=model["training"]["seconds"], trainSeeds=TRAIN, scaleSeeds=SCALE,
                 calSeeds=CAL, searchSeeds=SEARCH, tuneSeeds=TUNE,
                 evidence={k: groups[0][k].tolist() for k in ("ids", "ratios", "labels", "missing")})
    return model


def repeat(team, controllers, seed, data, pool, archive_row, gpu):
    """历史第61课。沿用第64课四轮真实执行；名单外提议在原力度下补算。"""
    ids = data["ids"]
    ratios, routes = archive_row["ratios"], archive_row["routes"]
    baseline = env.disturbance(N, seed, 1)[1]
    torch.testing.assert_close(ratios[:, 0], baseline, rtol=0, atol=1e-6)
    labels, missing = value.matched_labels(routes, archive_row["real"].bool(), ids)
    assert not missing[:, 0].any()
    assert torch.equal(labels[:, :, 0][~missing], data["cap"][~missing])
    labels[:, :, 0] = data["cap"]
    i, j = missing.nonzero(as_tuple=True)
    if len(i):
        op, wall = env.inputs(seed, True)
        action = pool[i, ids[i, j], None]
        for trial in range(1, 4):
            ratio = ratios[i, trial]
            played = env.execute(team, controllers, tuple(z[i] for z in op), wall[i],
                                 torch.full_like(i, 4), action, ratio, torch.zeros_like(ratio), gpu)
            labels[i, j, trial] = played["strict"][:, 0]
    assert torch.equal(labels[:, 1][ids[:, 1] == ids[:, 2]], labels[:, 2][ids[:, 1] == ids[:, 2]])
    return dict(**data, labels=labels, ratios=ratios, missing=missing)


def quality(p, target):
    """统计区分能力和概率误差。AUC 对同分的正负例各给半分。"""
    p = p.double()
    gap = p[target, None]-p[~target]
    auc = (int((gap > 0).sum())+.5*int((gap == 0).sum()))/gap.numel() if gap.numel() else None
    return dict(n=len(p), positive=int(target.sum()), distinct=len(p.unique()), auc=auc,
                mean=float(p.mean()) if len(p) else None,
                brier=float((p-target.double()).square().mean()) if len(p) else None)


def diagnosis(d, normal, cap):
    mask = d["fault"] == 1
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    y = cap.gather(1, choice)
    local, full = value.base.masks(d["diverse"], d["valid"])
    old, inside, extra, dead = value.base.events(cap, local, full).unbind(1)
    expand = d["reopen"]
    scope = torch.where(d["oldOpen"][:, None], full, local)
    eligible = (cap & scope).sum(1)
    active = d["oldProposal"] != 0
    idle = ~old & ~active & (eligible > 0)
    n = torch.arange(len(old))
    proposal = cap[n, d["priorProposal"]]
    target = ~old & proposal

    def count(flag):
        return int((mask & flag).sum())

    def delta(a, b):
        return dict(saved=count(~a & b), spoiled=count(a & ~b), picked=count(b))

    def route(i):
        won = y[:, i]
        r = delta(old, won)
        return dict(**r, changed=count(choice[:, i] != 0), net=r["saved"]-r["spoiled"],
                    inside=count(inside & won), extra=count(extra & won))

    # 仅在判卷时使用正式故障标签。按每批实际重搜数和旧审查实际放行数作等量比较。
    def top(score, used):
        out = torch.zeros_like(mask)
        for batch in n.split(3*N):
            ids = batch[mask[batch]]
            k = int(used[ids].sum())
            out[ids[score[ids].argsort(descending=True, stable=True)[:k]]] = True
        return out

    expected = 0.
    for batch in n.split(3*N):
        ids = batch[mask[batch]]
        a, b = y[ids, 6].int(), y[ids, 7].int()
        expected += int(a.sum())+int(expand[ids].sum())*int((b-a).sum())/len(ids)
    random = torch.rand(len(n), generator=torch.Generator().manual_seed(69069))
    matched, approvals = [], []
    for score in (d["oldSearch"], random, d["initialValue"], d["searchValue"]):
        use = top(score, expand)
        result = torch.where(use, y[:, 7], y[:, 6])
        matched.append(dict(opened=count(use), found=count(extra & use), **delta(y[:, 6], result)))
    for key in ("oldValue", "priorValue", "singleValue", "multiValue"):
        use = top(d[key], choice[:, 2] != 0)
        approvals.append(dict(used=count(use), recovered=count(idle & use & proposal),
                              missed=count(target & ~use), **delta(old, torch.where(use, proposal, old))))
    prior = mask & active
    fields = ("oldSave", "singleSave", "multiSave")
    misses = dict(n=count(idle), unique=count(idle & (eligible == 1)), raw=count(idle & cap[n, d["priorFirst"]]),
                  proposed=count(idle & proposal), approved=count(idle & y[:, 3]), single=count(idle & y[:, 4]),
                  multi=count(idle & y[:, 5]), final=count(idle & y[:, 8]))
    offered = cap[n, d["proposal"]]
    reachable = (cap & torch.where(expand[:, None], full, local)).any(1)
    stages = dict(closed=count(extra & ~expand), wrong=count(~old & reachable & ~offered),
                  veto=count(~old & offered & ~y[:, 8]), saved=count(~old & y[:, 8]),
                  protected=count(old & ~offered & y[:, 8]), spoiled=count(old & ~y[:, 8]),
                  ceiling=count(old | offered))
    assert stages["closed"]+stages["wrong"]+stages["veto"]+stages["saved"] == count(inside | extra)
    return dict(n=int(mask.sum()), stages=stages, first=count(old), possible=count(inside), extra=count(extra), dead=count(dead),
                available=count(~dead), opened=count(expand), found=count(extra & expand), added=count(extra & y[:, 8]),
                idle=misses, matched=matched, randomExpected=expected, approvals=approvals,
                quality=[quality(d[k][prior], target[prior]) for k in fields],
                qualityAll=[quality(d[k][mask], target[mask]) for k in fields[1:]],
                vsPrior=delta(y[:, 2], y[:, 8]), vsLocal=delta(y[:, 6], y[:, 8]),
                routes=[route(i) for i in range(len(POLICIES))])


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
    assert torch.equal(r["choice"][:, :3], past("choice")[:, [0, 1, 8]])
    for k in ("anchor", "state", "flat", "top5", "diverse"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert info["idle"]["n"] == 49 and info["idle"]["unique"] == 31
    assert info["quality"][0]["n"] == 115 and info["quality"][0]["distinct"] == 1
    assert torch.equal(r["oldOpen"], past("reopen")) and torch.equal(r["oldProposal"], past("proposal"))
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
                trainSeeds=TRAIN, scaleSeeds=SCALE, searchSeeds=SEARCH, tuneSeeds=TUNE, calibrationSeeds=CAL,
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
    net = earlier_eval.load_model()
    previous = prior.load_model(), net, earlier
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
        for lesson in (61, 66, 67):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    old = earlier_eval.decide(net, earlier, visible, ref, opened, gpu)
                    torch.testing.assert_close(old["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    data = value.example(previous[:2], visible, old, torch.tensor(audit["four_strict"][row]))
                    if s in TRAIN:
                        source = earlier[0][0]
                        pos = source["trainSeeds"].index(s)*N
                        entry = {k: torch.tensor(v[pos:pos+N]) for k, v in source["evidence"].items()}
                        data = repeat(models[i], controllers, s, data, visible["pool"], entry, gpu)
                    examples[s] = data

        model = train(examples)
        NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")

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
    ("放行练习 · 50", 50, [25, 15]),
    ("新提议 · 47", 47, [23, 19]),
    ("新提议 · 26", 26, [9, 10]),
    ("同一条建议 · 29", 29, [22, 19]),
    ("四轮审查 · 75", 75, [23, 11]),
    ("两种范围 · 111", 111, [23, 25]),
    ("两种范围 · 12", 12, [10, 8]),
    ("改变首选 · 68", 68, [8, 12]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson69 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
