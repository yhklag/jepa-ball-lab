"""第70课。区分四条名单能否覆盖赢家、模型能否选中、保护是否误拦。"""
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
import lesson68_eval as correction
import lesson69_eval as prior
import lesson70_value as value
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson70_value import POLICIES, decide

OLD, N = env.OLD, env.N
HISTORY = prior.TEST+prior.CHECK
TEST = (70101, 70102, 70103)
CHECK = (70201, 70202, 70203)
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank",
          "valid", "oldProposal", "oldPick", "oldFour", "four", "point", "joint", "key", "margin")
TRAIN = tuple(lesson*1000+100*b+i for lesson in range(61, 68) for b in (1, 2) for i in (1, 2, 3))
SCALE = (68101, 68102, 68103)
CAL = (68201, 68202, 68203)
NETWORK = RUNS/"lesson70_value.json"
REPORT = RUNS/"lesson70.json"


def train(examples):
    groups = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, SCALE, CAL)]
    start = perf_counter()
    model = value.fit(*groups)
    model.update(trainSeconds=perf_counter()-start, trainSeeds=TRAIN, scaleSeeds=SCALE, calSeeds=CAL,
                 weights=value.WEIGHTS, evidence={k: groups[0][k].tolist() for k in ("ids", "y")})
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def historical(visible, ref, opened, upstream, gpu):
    """重放第69课在线路径，旧题标签和补算的全池结果不进提议器。"""
    net69, (net68, net67, previous) = upstream
    old = safety.decide(previous[1], previous[0], visible, ref, opened, gpu)
    data = {k: old[k] for k in value.last.last.BASE}
    _, _, final = value.last.policy(net69, (net68, net67), visible, data, opened, gpu, None)
    return final[1][:, :4], old["counts"][:, 8]


def diagnosis(d, normal, cap):
    selected = d["fault"] == 1
    ids = torch.arange(len(cap))
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    y = cap.gather(1, choice)
    old = y[:, 0]
    four = d["four"]
    pair = four[:, :2]
    menus = (choice[:, :1], choice[:, 1:2], pair, pair, d["oldFour"], four, four, four, four)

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

    def accuracy(p):
        # 在相同的四条上，用全体限幅题和有胜负差异的子集分别检查概率与排序。
        truth = cap.gather(1, four)[selected]
        pred = p[selected, :, 1]
        distinct = truth.any(1) & ~truth.all(1)
        pair = truth[:, :, None] & ~truth[:, None, :]
        diff = (pred[:, :, None]-pred[:, None, :])[pair]
        order = ((diff > 0).float()+.5*(diff == 0).float()).mean() if len(diff) else None
        return dict(different=int(distinct.sum()), pairs=len(diff), accuracy=float(order) if len(diff) else None,
                    brier=float((pred-truth.float()).square().mean()))

    need = cap.gather(1, four).any(1)
    fixed = cap.gather(1, d["oldFour"]).any(1)
    full = (cap & (torch.arange(9) < d["valid"][:, None])).any(1)
    switch = (choice[:, 7] != 0) & (choice[:, 8] == 0)
    return dict(n=int(selected.sum()), available=count(full), added=count(~fixed & need),
                removed=count(fixed & ~need), protected=count(switch & old & ~y[:, 7]),
                blocked=count(switch & ~old & y[:, 7]), routes=[route(i, m) for i, m in enumerate(menus)],
                matched=[equal(i, 8) for i in (5, 6, 7)], vsPrior=delta(y[:, 2], y[:, 8]),
                oldBudget=[equal(i, 2) for i in (5, 6, 7)],
                quality=[accuracy(p) for p in (value.take(d["point"], four), d["joint"], d["key"])])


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
    for k in ("anchor", "state", "flat", "valid"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert info["routes"][3]["coverage"] == 101 and info["routes"][4]["coverage"] == 141
    assert torch.equal(r["oldFour"], past("order")[:, 8, :4])
    assert torch.equal(r["oldProposal"], past("proposal"))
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
        for i, width in ((0, 1), (2, 2), (3, 2)):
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


def control_costs(model, visible, ref, ranked):
    """单独测各对照从上课前四出发的新增路径，不向其收取其他组的推理时间。"""
    elapsed = []
    for i in range(3, 8):
        start = perf_counter()
        old, valid = ranked["order"][:, 2, :4], ranked["valid"]
        x = value.features(visible, ref)
        menu = old[:, :2] if i == 3 else old if i == 4 else value.complement(x, valid, old)
        if i <= 5:
            p = value.predict(model["point"], x)
            scores = value.score(p).gather(1, menu)
        else:
            context = value.compare(value.take(x, menu))
            p = value.predict(model["joint" if i == 6 else "key"], context)
            scores = value.score(p)
        _, order = value.rank(menu, scores)
        elapsed.append(perf_counter()-start)
        assert torch.equal(order, ranked["order"][:, i])
    return elapsed


def benchmark(model, previous, visible, ref, opened, gpu, seed, ranked):
    """等同一批场景，取三次配对测量中增量居中的一轮。"""
    rows = []
    for _ in range(3):
        clock = dict(seed=seed, n=len(visible["pool"]))
        again = decide(model, previous, visible, ref, opened, gpu, clock)
        for key in again:
            assert torch.equal(again[key], ranked[key]), (seed, key)
        clock["controls"] = control_costs(model, visible, ref, ranked)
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
    controls = []
    for group in range(3, 8):
        seconds = sum(sorted(row["controls"][group-3] for row in c["repeats"])[1] for c in clocks)
        gain = sum(b["diagnosis"]["routes"][group]["picked"]-b["diagnosis"]["routes"][2]["picked"]
                   for b in (first, second))
        controls.append(dict(group=group, seconds=seconds, net=gain, perSecond=gain/seconds))
    return dict(**totals, controls=controls, train=model["trainSeconds"], batches=clocks, rates=rates)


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
                trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL, weights=model["weights"],
                oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second), training=model["training"],
                calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def paired_trials(models, controllers, archive64, examples, gpu):
    """第 61 课四条路线共用四次限幅，补齐缺失的实测执行，只在事后配对对照中使用。"""
    source = json.loads((RUNS/"lesson61.json").read_text("utf8"))
    paired = []
    for j, seed in enumerate(prior.TRAIN):
        i = j % 3
        audit = (source, source["confirm"])[j//3]["stats"][4]["audit"]
        actions = torch.tensor(audit["pool"][i*N:(i+1)*N])
        pos = archive64["trainSeeds"].index(seed)*N
        record = {k: torch.tensor(v[pos:pos+N]) for k, v in archive64["evidence"].items()}
        ex = examples[seed]
        data = dict(ids=ex["ids"], cap=ex["y"][:, :, 1].bool())
        paired.append(prior.repeat(models[i], controllers, seed, data, actions, record, gpu))
    return env.join(paired)


def extra_checks(report, model, examples, paired, diagnostics):
    """正式选择和判卷固定后，比较同额重搜与同一限幅标签的重复测量。"""
    train61, scale = [env.join([examples[s] for s in seeds]) for seeds in (prior.TRAIN, SCALE)]
    assert torch.equal(train61["ids"], paired["ids"])
    labels = paired["labels"].float()
    assert torch.equal(labels[:, :, 0], train61["y"][:, :, 1])
    x, sx = [value.compare(a["x"]) for a in (train61, scale)]
    start = perf_counter()
    models = []
    with closing(value.Trainer()) as card:
        for trials in (1, 4):
            y = train61["y"].clone()
            y[:, :, 1] = labels[:, :, :trials].mean(2)
            heads = []
            for seed in range(7000, 7005):
                idx = torch.randint(len(x), (len(x),), generator=torch.Generator().manual_seed(seed))
                heads.append(value.learn(x[idx], y[idx], sx, scale["y"], seed, card))
            models.append(heads)
    result = dict(trainSeconds=perf_counter()-start, trainSeeds=prior.TRAIN,
                  trials={k: v.tolist() for k, v in paired.items() if k != "cap"}, batches=[])
    for batch in (report, report["confirm"]):
        d = env.join([diagnostics[s] for s in batch["seeds"]])
        audit = batch["stats"][4]["audit"]
        menu, valid, choice = [torch.tensor(audit[k]) for k in ("four", "valid", "choice")]
        actual = torch.tensor(audit["four_strict"])[:, 1]
        idx = torch.where(torch.tensor(audit["fault"]) == 1)[0]
        context = value.compare(value.take(d["x"], menu))
        trials = []
        for heads in models:
            p = value.predict(heads, context)
            _, order = value.rank(menu, value.score(p))
            trials.append(dict(pick=order[:, 0].tolist(), cap=p[:, :, 1].tolist()))

        # 两次都保留四条，区别仅为是否重搜第 69 课的非零提议。
        picks = []
        for k in ("localProposal", "fullProposal"):
            pair = torch.stack([torch.zeros_like(valid), d[k]], 1)
            ids = value.complement(d["x"], valid, pair)
            scores = value.score(value.predict(model["key"], value.compare(value.take(d["x"], ids))))
            ranks = [value.rank(ids, scores)[1][:, 0]]
            scores[:, 0] += model["calibration"]["fee"]
            ranks.append(value.rank(ids, scores)[1][:, 0])
            picks.append(torch.stack(ranks, 1))
        local, full = picks
        assert torch.equal(torch.where(d["reopen"][:, None], full, local), choice[:, 7:9])
        k = int(d["reopen"][idx].sum())
        priority = dict(random=torch.rand(len(valid), generator=torch.Generator().manual_seed(69069)),
                        initial=d["initialValue"], final=d["searchValue"])
        budgets = {}
        for name, score in priority.items():
            selected = idx[score[idx].argsort(descending=True, stable=True)[:k]]
            route = local.clone()
            route[selected] = full[selected]
            won = actual.gather(1, route)[idx]
            base = actual.gather(1, local)[idx]
            budgets[name] = dict(rows=selected.tolist(), wins=won.sum(0).tolist(),
                                 saved=(won & ~base).sum(0).tolist(), lost=(base & ~won).sum(0).tolist())
        result["batches"].append(dict(trials=trials, opened=k, local=local.tolist(), full=full.tolist(),
                                      priorities={n: t.tolist() for n, t in priority.items()}, budgets=budgets))
    return result


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    earlier = ((archive.load_model(), thresholds.load_model()), safety.load_model())
    net = earlier_eval.load_model()
    previous = prior.load_model(), (correction.load_model(), net, earlier)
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
        for lesson in range(61, 69):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    order, valid = historical(visible, ref, opened, previous, gpu)
                    torch.testing.assert_close(visible["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    labels = [torch.tensor(audit[k][row]) for k in ("four_strict", "four_hit", "proof")]
                    examples[s] = value.example(visible, ref, order, valid, *labels)
        model = train(examples)
        diagnostics = {}

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            audit = diagnostics.setdefault(s, {}) if s in TEST+CHECK else None
            ranked = decide(model, previous, visible, ref, opened, gpu, audit=audit)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(benchmark(model, previous, visible, ref, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        report = package(model, gpu.device, run, clocks)
        paired = paired_trials(models, controllers, earlier[0][0], examples, gpu)
    report["extraChecks"] = extra_checks(report, model, examples, paired, diagnostics)
    return report


CASES = (
    ("四条选一 · 58", 58, [24, 9]),
    ("扩大名单 · 171", 171, [23, 13]),
    ("门槛两侧 · 52", 52, [7, 16]),
    ("正常和限幅 · 75", 75, [23, 11]),
    ("另两条路 · 41", 41, [24, 9]),
    ("换名单 · 13", 13, [23, 12]),
    ("重回上课 · 50", 50, [25, 15]),
    ("一局反例 · 184", 184, [25, 16]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson70 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
