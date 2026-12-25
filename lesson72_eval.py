"""第72课。冻结四条名单，在同一开场分开检验后悔、对决、换板与停算。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson69_eval as previous69
import lesson70_eval as previous70
import lesson71_eval as prior
import lesson72_value as value
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson72_value import POLICIES

OLD, N = env.OLD, env.N
HISTORY = prior.TEST+prior.CHECK
TEST = (72101, 72102, 72103)
CHECK = (72201, 72202, 72203)
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank",
          "valid", "menu", "gain", "risk", "regret", "duel", "start", "levels", "panels", "evidence", "lead")
TRAIN = prior.TRAIN+prior.SCALE
SCALE = prior.CAL
CAL = previous70.TEST+previous70.CHECK
NETWORK = RUNS/"lesson72_value.json"
REPORT = RUNS/"lesson72.json"


def train(examples):
    groups = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, SCALE, CAL)]
    model = value.fit(prior.load_model(), *groups)
    model.update(trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def diagnosis(d, normal, cap):
    selected = d["fault"] == 1
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    y = cap.gather(1, choice)
    old = y[:, 0]

    def count(flag):
        return int((flag & selected).sum())

    routes, missed, compute = [], [], []
    for i, won in enumerate(y.T):
        menu = choice[:, i:i+1] if i < 2 else d["menu"]
        available = cap.gather(1, menu)
        unique = available.sum(1) == 1
        saved, spoiled = count(won & ~old), count(~won & old)
        routes.append(dict(picked=count(won), coverage=count(available.any(1)), saved=saved, spoiled=spoiled,
                           net=saved-spoiled, changed=count(choice[:, i] != 0), unique=count(unique),
                           alone=count(won & unique), shared=count((normal.gather(1, menu) & available).any(1))))
        miss = available.any(1) & ~won
        returned = miss & (choice[:, i] == 0)
        second_won = cap.gather(1, d["order"][:, i, 1:2]).squeeze(1)
        missed.append(dict(miss=count(miss), returned=count(returned), first=count(returned & second_won),
                           lower=count(returned & ~second_won), wrong=count(miss & ~returned)))
    for paths in d["panels"][selected].unbind(1):
        rounds = (paths >= 0).sum(1)
        compute.append(dict(n=len(paths), rounds=int(rounds.sum()), stopped=int((rounds < 3).sum()),
                            switched=int((paths > 0).any(1).sum()), hist=rounds.bincount(minlength=4).tolist()))
    full = (cap & value.prior.legal(d["valid"])).any(1)
    return dict(n=int(selected.sum()), routes=routes, missed=missed, compute=compute, available=count(full))


def matched(d, normal, cap):
    """事后诊断专用。按第71课无复核组的改选量或同场正常损失对齐，不参与线上选路。"""
    n = torch.where(d["fault"] == 1)[0]
    old = normal[n, 0]
    baseline = d["choice"][n, 3]
    switches = int((baseline != 0).sum())
    losses = int((old & ~normal[n, baseline]).sum())
    result = []
    for i in (3, 4, 5):
        scores = d["scores"][n, i]
        best, j = scores[:, 1:].max(1)
        order = (best-scores[:, 0]).argsort(descending=True, stable=True)
        harm = (old & ~normal[n, j+1])[order].long().cumsum(0)

        def prefix(limit):
            choice = torch.zeros_like(j)
            top = order[:limit]
            choice[top] = j[top]+1
            return dict(changed=limit, lost=int((old & ~normal[n, choice]).sum()),
                        wins=int(cap[n, choice].sum()))

        result.append(dict(group=i, sameCount=prefix(switches), lossLimit=prefix(int((harm <= losses).sum()))))
    return result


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
    detail["matched"] = matched(d, normal, cap)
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
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 9, 6]])
    for k in ("anchor", "state", "flat", "valid"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert (info["missed"][2]["miss"], info["missed"][2]["returned"]) == (73, 66)
    assert torch.equal(r["menu"], past("menu"))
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
        for i, width in ((0, 1), (1, 1)):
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


def benchmark(model, model71, visible, old, opened, gpu, seed, ranked):
    """从第70课冻结输出开始，独立重做每条路径。轮换顺序，按种子和组取三次中位数。"""
    repeats = []
    for repeat in range(3):
        times = [0.]*10
        for step in range(8):
            mode = 2+(step+3*repeat) % 8
            t = perf_counter()
            if mode == 2:
                info = prior.value.propose(model71, visible, old)
                (_, order), *_ = prior.value.review_group(info, old["pool"], opened, 9, gpu)
            else:
                x = previous70.value.features(visible, old)
                menu, _ = prior.value.shortlist(model71, x, old["four"][:, :2], old["valid"])
                if mode == 3:
                    rule = model71["calibration"]
                    risk = prior.value.risks(model71, x, menu)
                    score = prior.value.utility(risk, rule["penalty"], rule["fee"])
                else:
                    score, _, _ = value.decision(model, x, menu, compare=mode != 4)
                if mode < 6:
                    _, order = value.rank(menu, score)
                else:
                    levels = prior.value.schedule(x)[0][:, :3]
                    actions = value.take(old["pool"], menu)
                    (_, order), paths, evidence, lead = value.stress(opened, menu, actions, levels, score, mode, gpu)
            times[mode] = perf_counter()-t
            assert torch.equal(order, ranked["order"][:, mode])
            if mode >= 6:
                for k, v in (("panels", paths), ("evidence", evidence), ("lead", lead)):
                    torch.testing.assert_close(v, ranked[k][:, mode-6], rtol=0, atol=1e-6)
        repeats.append(times)
    return dict(seed=seed, n=len(order), repeats=repeats, seconds=[sorted(x)[1] for x in zip(*repeats)])


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)

    def comparison(batches, measures, group, base=2):
        before = sum(c["seconds"][base] for c in measures)
        after = sum(c["seconds"][group] for c in measures)
        seconds = after-before
        net = sum(b["diagnosis"]["routes"][group]["picked"]-b["diagnosis"]["routes"][base]["picked"]
                  for b in batches)
        return dict(base=before, final=after, seconds=seconds, net=net,
                    perSecond=net/seconds if seconds > 0 else None)

    rates = [comparison(b, t, 9) for b, t in (([first], clocks[:3]), ([second], clocks[3:]),
                                               ([first, second], clocks))]
    groups = [None, None]
    for i in range(2, 10):
        v = comparison([first, second], clocks, i)
        groups.append(dict(group=i, seconds=v["final"], delta=v["seconds"], net=v["net"], perSecond=v["perSecond"]))
    increments = [dict(source=a, target=b, **comparison([first, second], clocks, b, a))
                  for a, b in ((4, 5), (5, 7), (5, 9), (6, 8), (8, 9))]
    return dict(increments=increments, n=sum(c["n"] for c in clocks), train=model["trainSeconds"], groups=groups,
                batches=clocks, rates=rates, **rates[-1])


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 9, 6]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL, weights=value.WEIGHTS,
                oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second), training=model["training"],
                calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    earlier = ((previous70.archive.load_model(), previous70.thresholds.load_model()), previous70.safety.load_model())
    previous = previous69.load_model(), (previous70.correction.load_model(), previous70.earlier_eval.load_model(), earlier)
    model70, model71 = previous70.load_model(), prior.load_model()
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
        for lesson in range(61, 71):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    order, valid = previous70.historical(visible, ref, opened, previous, gpu)
                    torch.testing.assert_close(visible["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    pair = order[:, :2].sort(1).values
                    assert (pair[:, 0] == 0).all() and (pair < valid[:, None]).all()
                    y = torch.tensor(audit["four_strict"][row])
                    examples[s] = dict(x=previous70.value.features(visible, ref), pair=pair, valid=valid,
                                       normal=y[:, 0], cap=y[:, 1], proof=torch.tensor(audit["proof"][row]))
        model = train(examples)

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            old = previous70.value.decide(model70, previous, visible, ref, opened, gpu)
            if s in HISTORY:
                visible, old = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, old)]
                opened = env.lab.opening(*env.inputs(s, True))
            baseline = prior.value.review(model71, model70, visible, old, opened, gpu)
            ranked = value.review(model, visible, baseline, opened, gpu)
            if s in HISTORY:
                return ranked
            if s not in OLD:
                clocks.append(benchmark(model, model71, visible, old, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("0 号还是 7 号 · 50", 50, [25, 15]),
    ("提前停止 · 75", 75, [23, 11]),
    ("备选间较量 · 52", 52, [7, 16]),
    ("要不要改选 · 150", 150, [7, 19]),
    ("预演的作用 · 29", 29, [22, 19]),
    ("换板再停 · 7", 7, [7, 9]),
    ("两种审查 · 39", 39, [9, 19]),
    ("保留旧胜？ · 64", 64, [8, 21]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson72 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
