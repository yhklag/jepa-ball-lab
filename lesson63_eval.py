"""第63课。先锁定搜索、排序和保护，再揭晓每种动作的真实胜负。"""
from contextlib import closing
import json
from math import comb
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson61_eval as joint
import lesson62_eval as prior
import lesson62_value as old
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson63_value import POLICIES, decide, example, fit

OLD, N = env.OLD, env.N
TRAIN = last.TEST+last.CHECK+joint.TEST
CAL = joint.CHECK
HISTORY = prior.TEST+prior.CHECK
TEST = (63101, 63102, 63103)
CHECK = (63201, 63202, 63203)
NETWORK = RUNS/"lesson63_value.json"
REPORT = RUNS/"lesson63.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "uncertainty", "expand", "edge", "proposal", "values",
          "voi", "randomExpand", "cut", "risk", "uniform")


def random_tail(diff, expanded, score):
    """等额随机达到或超过学习组净胜数的精确概率。每区块只用抽签名额和三种结果的个数。"""
    distribution = {0: 1.}
    for effect, flags in zip(diff.split(N), expanded.split(N), strict=True):
        win, lose = int((effect > 0).sum()), int((effect < 0).sum())
        unchanged, k = len(effect)-win-lose, int(flags.sum())
        total = comb(len(effect), k)
        merged = {}
        for a in range(min(k, win)+1):
            for b in range(min(k-a, lose)+1):
                weight = comb(win, a)*comb(lose, b)*comb(unchanged, k-a-b)/total
                for net, p in distribution.items():
                    j = net+a-b
                    merged[j] = merged.get(j, 0.)+p*weight
        distribution = merged
    return sum(p for j, p in distribution.items() if j >= score)


def diagnosis(d, normal, cap, triple):
    n = torch.arange(len(cap))
    official = d["fault"] == 1
    valid = torch.arange(9) < (8+(d["state"] == 2))[:, None]
    top = d["top5"]
    first, second, third, fourth, fifth = cap.gather(1, top).T
    missed = ~first & (second | third)
    covered = first | second | third
    more = ~covered & (fourth | fifth)
    base = top[:, 0]
    assert torch.equal(base, d["choice"][:, 2])
    assert valid.gather(1, top).all()

    def count(mask):
        return int((official & mask).sum())

    routes = []
    for j in d["choice"].T:
        success = cap[n, j]
        gain = count(~first & success)
        loss = count(first & ~success)
        delta = sum(y[n, j].int()-y[n, base].int() for y in (normal, cap, triple))
        routes.append(dict(changed=count(j != base), picked=count(success), saved=gain, spoiled=loss,
                           net=gain-loss, rescued=count(missed & success), extra=count(~covered & success),
                           refused=count(missed & (j == base)), wrong=count(missed & ~success & (j != base)),
                           totalDelta=int(delta.sum()), switches=int((base != j).sum())))

    def change(a, b, outcome=cap, mask=official):
        left, right = outcome[n, a], outcome[n, b]
        return dict(switched=int(((a != b) & mask).sum()), saved=int((~left & right & mask).sum()),
                    spoiled=int((left & ~right & mask).sum()))

    choice = d["choice"]
    three, five, random, adaptive, direct, final = choice[:, 4:].T
    active = d["expand"]
    assert torch.equal(adaptive, torch.where(active, five, three))
    assert torch.equal(random, torch.where(d["randomExpand"], five, three))
    # 每块各自无放回抽 k 行。算期望时不能使用该块抽到正式限幅的行数来决定 k。
    diff = (cap[n, five].int()-cap[n, three].int())*official
    expected = routes[4]["picked"]
    for effect, flags, draw in zip(diff.split(N), active.split(N), d["randomExpand"].split(N), strict=True):
        assert flags.sum() == draw.sum()
        expected += float(flags.sum()*effect.sum())/len(flags)
    on = torch.ones_like(official)
    possible = covered | (active & more)
    return dict(n=count(on), available=count((cap & valid).any(1)), covered=count(covered), five=count(covered | more),
                first=count(first), second=count(~first & second), third=count(~first & ~second & third),
                missed=count(missed), expanded=count(active), adaptive=count(possible),
                withFallback=count(possible | cap[:, 0]), extraPossible=count(more), extraSeen=count(active & more),
                randomExpected=expected, randomExpanded=count(d["randomExpand"]), routes=routes,
                randomTail=random_tail(diff, active, routes[7]["picked"]-routes[4]["picked"]),
                search=change(three, adaptive), decision=change(adaptive, direct), safety=change(direct, final),
                uniform=change(direct, d["uniform"]), split=change(d["uniform"], final),
                lostOpportunity=count((~active) & (diff > 0)), avoided=count((~active) & (diff < 0)),
                vsPrior=change(choice[:, 3], final), vsFixed=change(three, final),
                normalSafety=change(direct, final, normal, on), allSafety=change(direct, final, cap, on),
                normalSplit=change(d["uniform"], final, normal, on),
                normalUniform=change(direct, d["uniform"], normal, on),
                predicted=float(d["voi"][official & active].sum()))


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
    detail = diagnosis(d, normal, cap, triple)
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
    assert torch.equal(r["choice"][:, :6], past("choice")[:, [0, 1, 2, 9, 4, 5]])
    for k in ("anchor", "state", "flat", "top5"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    prior_step = {k: sum(b["diagnosis"]["safety"][k] for b in (previous, previous["confirm"]))
                  for k in ("switched", "saved", "spoiled")}
    assert (prior_step["saved"], prior_step["spoiled"]) == (5, 14)
    fields = FIELDS+("choice", "fault", "order", "state", "four_strict", "proof")
    return dict(**diagnose(d), seeds=HISTORY, prior=prior_step, audit={k: d[k].tolist() for k in fields})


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


def benchmark(model, previous, reference, visible, ref, opened, gpu, seed, ranked):
    """同一开场交替重跑，取本课新增时长居中的整轮，保留三次原始读数。"""
    readings = []

    def run_new():
        row = dict(seed=seed, n=len(visible["pool"]))
        again = decide(model, previous, visible, ref, opened, gpu, seed, row)
        for key in again:
            assert torch.equal(again[key], ranked[key]), (seed, key)
        return row

    def run_previous():
        row = {}
        again = old.decide(previous, reference, visible, ref, opened, gpu, row)
        assert torch.equal(again["choice"][:, [0, 1, 2, 9, 4, 5]], ranked["choice"][:, :6])
        return row["base"]+row["total"]

    for i in range(3):
        if i == 1:
            prior_seconds, current = run_previous(), run_new()
        else:
            current, prior_seconds = run_new(), run_previous()
        readings.append(dict(**current, previous=prior_seconds))
    return dict(**sorted(readings, key=lambda x: x["total"])[1], repeats=readings)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    totals = {k: sum(c[k] for c in clocks) for k in
              ("n", "base", "gate", "more", "infer", "protect", "total", "control", "expanded", "previous")}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        def seconds(*keys):
            return sum(c[k] for c in measures for k in keys)

        def rate(net, t):
            return net/t if t > 0 else None

        net, search_net = score(9)-score(4), score(7)-score(4)
        t, search_time = seconds("total"), seconds("gate", "more")
        rates.append(dict(seconds=t, net=net, perSecond=rate(net, t), searchNet=search_net,
                          searchSeconds=search_time, searchRate=rate(search_net, search_time),
                          rankNet=score(8)-score(7), rankRate=rate(score(8)-score(7), seconds("infer")),
                          guardNet=score(9)-score(8), guardRate=rate(score(9)-score(8), seconds("protect")),
                          fixedNet=score(5)-score(4), fixedRate=rate(score(5)-score(4), seconds("control")),
                          vsPrior=score(9)-score(3), vsPriorTime=seconds("base", "total")-seconds("previous")))
    return dict(**totals, train=model["trainSeconds"], examples=model["exampleSeconds"],
                extraCalibration=model.get("extraCalibrationSeconds", 0.), batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :6], torch.tensor(ref[k])[:, 0, [0, 1, 2, 9, 4, 5]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second),
                threshold=model["threshold"], calibration=model["calibration"], riskCut=model["calibration"]["riskCut"],
                labels=model["labels"], validation=model["validation"], legacy=legacy, history=history, **first,
                confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def training(previous, fetch):
    examples, seconds = {}, 0.
    for lesson in (60, 61):
        prior = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
        for batch in (prior, prior["confirm"]):
            audit = batch["stats"][4]["audit"]
            for i, seed in enumerate(batch["seeds"]):
                visible, ref, stress, elapsed = fetch(i, seed)
                start = perf_counter()
                row = {k: torch.tensor(audit[k][i*N:(i+1)*N])
                       for k in ("pool", "test", "four_strict", "proof", "order")}
                for name in ("pool", "test"):
                    torch.testing.assert_close(ref[name], row[name], rtol=0., atol=1e-5)
                origin = 8 if lesson == 60 else 2
                assert torch.equal(ref["order"][:, 8], row["order"][:, origin])
                examples[seed] = example(previous, visible, ref, stress, row["four_strict"], row["proof"])
                seconds += elapsed+perf_counter()-start
    train, cal = [env.join([examples[s] for s in split]) for split in (TRAIN, CAL)]
    start = perf_counter()
    model = fit(train, cal)
    model.update(trainSeconds=perf_counter()-start, exampleSeconds=seconds, trainSeeds=TRAIN, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    previous, reference = prior.load_model(), joint.load_model()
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

        def fetch(i, s):
            visible, ref, _ = prepare_scene(i, s)
            visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
            top = ref["order"][:, 8, :5]
            op, wall = env.inputs(s, True)
            start = perf_counter()
            stress = old.pressure(env.lab.opening(op, wall), old.take(visible["pool"], top), old.draw(visible["x"]), gpu)
            return visible, ref, stress, perf_counter()-start

        model = training(previous, fetch)

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            ranked = decide(model, previous, visible, ref, opened, gpu, s)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(benchmark(model, previous, reference, visible, ref, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("种子 33 · 加测选错，重排救回", 33, [8, 7]),
    ("种子 158 · 错过第四名", 158, [8, 23]),
    ("种子 107 · 省下无益的计算", 107, [10, 11]),
    ("种子 22 · 不加测也能救回", 22, [26, 16]),
    ("种子 13 · 低风险也会输", 13, [23, 12]),
    ("种子 64 · 分档保护救回", 64, [8, 21]),
    ("种子 58 · 分档保护改坏", 58, [24, 9]),
    ("种子 15 · 名单外的退路", 15, [7, 18]),
    ("种子 184 · 拦下冒险改选", 184, [25, 16]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson63 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
