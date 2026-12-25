"""第71课。冻结旧控制器，分离名单、审查和固定预算下的算力分配。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson69_eval as previous69
import lesson70_eval as prior
import lesson71_value as value
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson71_value import POLICIES

OLD, N = env.OLD, env.N
HISTORY = prior.TEST+prior.CHECK
TEST = (71101, 71102, 71103)
CHECK = (71201, 71202, 71203)
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank",
          "valid", "oldFour", "four", "key", "menu", "gain", "risk", "net", "learned", "champion",
          "draws", "slots", "diff", "budget")
TRAIN = prior.TRAIN
SCALE = prior.SCALE+prior.CAL
CAL = previous69.TEST+previous69.CHECK
NETWORK = RUNS/"lesson71_value.json"
REPORT = RUNS/"lesson71.json"


def train(examples):
    groups = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, SCALE, CAL)]
    model = value.fit(*groups)
    model.update(trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def diagnosis(d, normal, cap):
    selected = d["fault"] == 1
    ids = torch.arange(len(cap))
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    y = cap.gather(1, choice)
    old = y[:, 0]
    four, menu = d["four"], d["menu"]
    pair = torch.stack([choice[:, 0], d["champion"]], 1)
    menus = (choice[:, :1], choice[:, 1:2], four, four, menu, pair, menu, menu, menu, menu)

    def count(flag):
        return int((flag & selected).sum())

    def delta(before, after):
        return dict(saved=count(~before & after), spoiled=count(before & ~after), picked=count(after))

    def route(i, menu):
        cmd = value.take(d["pool"], menu)
        j, k = torch.triu_indices(menu.size(1), menu.size(1), 1)
        diff = cmd[:, j]-cmd[:, k]
        near = ((diff[:, :, 2] == 0) & (diff[:, :, :2].norm(dim=2) < .1)).any(1)
        clean, limited = normal.gather(1, menu), cap.gather(1, menu)
        unique = limited.sum(1) == 1
        shared = (clean & limited).any(1)
        conflict = clean.any(1) & limited.any(1) & ~shared
        gain = delta(old, y[:, i])
        return dict(**gain, changed=count(choice[:, i] != 0), net=gain["saved"]-gain["spoiled"],
                    coverage=count(limited.any(1)), unique=count(unique), alone=count(unique & y[:, i]),
                    normal=count(clean.any(1)), shared=count(shared), conflict=count(conflict), near=count(near))

    def equal(i, budget):
        # 仅在判卷时按各批实际改选数截断。推理看不到故障或全批排序。
        scores = d["scores"][:, i]
        best, route_id = scores[:, 1:].max(1)
        margin = best-scores[:, 0]
        use = torch.zeros_like(selected)
        for batch in ids.split(3*N):
            rows = batch[selected[batch]]
            k = int((choice[rows, budget] != 0).sum())
            use[rows[margin[rows].argsort(descending=True, stable=True)[:k]]] = True
        result = torch.where(use, cap[ids, route_id+1], old)
        return dict(used=count(use), **delta(old, result))

    before = cap.gather(1, four).any(1)
    after = cap.gather(1, menu).any(1)
    full = (cap & value.legal(d["valid"])).any(1)
    blocked, protected = y[:, 3] & ~y[:, 2], y[:, 2] & ~y[:, 3]
    return dict(n=int(selected.sum()), available=count(full), added=count(after & ~before),
                removed=count(before & ~after), blocked=count(blocked), protected=count(protected),
                rescued=count(blocked & y[:, 9]), regressed=count(protected & ~y[:, 9]),
                routes=[route(i, m) for i, m in enumerate(menus)],
                matched=[equal(i, 9) for i in range(5, 10)], vsPrior=delta(y[:, 2], y[:, 9]))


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
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 8, 7]])
    for k in ("anchor", "state", "flat", "valid"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert (info["blocked"], info["protected"]) == (22, 6)
    assert torch.equal(r["four"], past("four"))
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
        for i, width in ((0, 1), (1, 1), (5, 2)):
            row = rows[i]
            for item in (row["clean"], row["shock"], *row["byFault"]):
                item["top"][width:] = [None]*(3-width)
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


def cost_without_pressure(model, model70, visible, old, ranked):
    """前三个对照分别从已有候选出发，组6无须计算组4的综合首选。"""
    times = []
    for group in (4, 5, 6):
        start = perf_counter()
        x = prior.value.features(visible, old)
        menu, _ = value.shortlist(model, x, old["four"][:, :2], old["valid"])
        if group != 6:
            learned = prior.value.predict(model70["key"], prior.value.compare(value.take(x, menu)))
            scores, order = value.rank(menu, prior.value.score(learned))
            if group == 5:
                menu = torch.stack([menu[:, 0], scores[:, 1:].argmax(1)+1], 1)
        if group != 4:
            pred = value.risks(model, x, menu)
            cal = model["calibration"]
            _, order = value.rank(menu, value.utility(pred, cal["penalty"], cal["fee"]))
        times.append(perf_counter()-start)
        assert torch.equal(order, ranked["order"][:, group])
    return times


def benchmark(model, model70, upstream, visible, ref, opened, gpu, seed, ranked):
    """只计上线需要的计算。独立执行每组九对，轮换计时顺序，不为别组的结果付费。"""
    rows = []
    for repeat in range(3):
        base = {}
        old = prior.value.decide(model70, upstream, visible, ref, opened, gpu, base)
        start = perf_counter()
        info = value.propose(model, visible, old)
        common = perf_counter()-start
        times = [0.]*3
        for i in range(3):
            mode = 7+(i+repeat) % 3
            start = perf_counter()
            (_, order), slots, diff, budget = value.review_group(info, old["pool"], opened, mode, gpu)
            times[mode-7] = perf_counter()-start
            assert torch.equal(order, ranked["order"][:, mode])
            for k, v in (("slots", slots), ("budget", budget), ("diff", diff)):
                torch.testing.assert_close(v, ranked[k][:, mode-7], rtol=0, atol=1e-6)
        early = cost_without_pressure(model, model70, visible, old, ranked)
        total = common+times[2]
        rows.append(dict(seed=seed, n=len(order), common=common, stress=times[2], total=total,
                         base=base["final"], final=base["final"]+total, early=early, controls=[common+t for t in times]))
    return dict(**sorted(rows, key=lambda x: x["total"])[1], repeats=rows)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    fields = ("n", "common", "base", "final", "stress", "total")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(9)-score(2)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"] if t["total"] > 0 else None,
                          base=t["base"], final=t["final"]))
    controls = []
    for group in range(4, 10):
        key = "early" if group < 7 else "controls"
        measured = [sorted(row[key][(group-4) % 3] for row in c["repeats"])[1] for c in clocks]
        seconds = totals["total"] if group == 9 else sum(measured)
        gain = sum(b["diagnosis"]["routes"][group]["picked"]-b["diagnosis"]["routes"][2]["picked"]
                   for b in (first, second))
        controls.append(dict(group=group, seconds=seconds, net=gain, perSecond=gain/seconds))
    return dict(**totals, early=controls[:3], controls=controls[3:], train=model["trainSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 8, 7]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL, weights=previous["weights"],
                oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second), training=model["training"],
                calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    earlier = ((prior.archive.load_model(), prior.thresholds.load_model()), prior.safety.load_model())
    previous = previous69.load_model(), (prior.correction.load_model(), prior.earlier_eval.load_model(), earlier)
    model70 = prior.load_model()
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
        for lesson in range(61, 70):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    order, valid = prior.historical(visible, ref, opened, previous, gpu)
                    torch.testing.assert_close(visible["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    pair = order[:, :2].sort(1).values
                    assert (pair[:, 0] == 0).all() and (pair < valid[:, None]).all()
                    y = torch.tensor(audit["four_strict"][row])
                    examples[s] = dict(x=prior.value.features(visible, ref), pair=pair, valid=valid,
                                       normal=y[:, 0], cap=y[:, 1], proof=torch.tensor(audit["proof"][row]))
        model = train(examples)

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            old = prior.value.decide(model70, previous, visible, ref, opened, gpu)
            if s in HISTORY:
                visible, old = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, old)]
                opened = env.lab.opening(*env.inputs(s, True))
            ranked = value.review(model, model70, visible, old, opened, gpu)
            if s in HISTORY:
                return ranked
            if s not in OLD:
                clocks.append(benchmark(model, model70, previous, visible, ref, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("救回 8 号 · 58", 58, [24, 9]),
    ("保护有用 · 75", 75, [23, 11]),
    ("另审一条 · 31", 31, [26, 15]),
    ("改变分配 · 28", 28, [9, 21]),
    ("复核后改选 · 2", 2, [23, 14]),
    ("分散测试 · 40", 40, [7, 22]),
    ("改坏旧胜 · 72", 72, [8, 23]),
    ("换一份名单 · 50", 50, [25, 15]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson71 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
