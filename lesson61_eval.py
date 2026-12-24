"""第61课。分开统计可救上限、实际改选、旧胜损失与新增复核时间。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson61_value import POLICIES, decide, example, fit

OLD, N = env.OLD, env.N
TRAIN = tuple(1000*l+j for l in (57, 58) for j in (101, 102, 103, 201, 202, 203))
CAL = last.HISTORY
HISTORY = last.TEST+last.CHECK
TEST = (61101, 61102, 61103)
CHECK = (61201, 61202, 61203)
NETWORK = RUNS/"lesson61_value.json"
REPORT = RUNS/"lesson61.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top3",
          "trialRatios", "stress", "gain", "loss", "net")


def diagnosis(d, normal, cap, bad, triple):
    n = torch.arange(len(cap))
    official = d["fault"] == 1
    valid = torch.arange(9) < (8+(d["state"] == 2))[:, None]
    top = d["top3"]
    first, second, third = cap.gather(1, top).T
    missed = ~first & (second | third)
    base = top[:, 0]
    assert torch.equal(base, d["choice"][:, 2])

    def count(mask):
        return int((official & mask).sum())

    routes = []
    for j in d["choice"].T:
        success = cap[n, j]
        gain = count(~first & success)
        loss = count(first & ~success)
        delta = sum(y[n, j].int()-y[n, base].int() for y in (normal, cap, triple))
        routes.append(dict(changed=count(j != base), picked=count(success), saved=gain, spoiled=loss,
                           net=gain-loss, rescued=count(missed & success), totalDelta=int(delta.sum()),
                           better=int((delta > 0).sum()), worse=int((delta < 0).sum()), switches=int((base != j).sum())))
    return dict(n=int(official.sum()), available=count((cap & valid).any(1)), covered=count(first | second | third),
                first=count(first), second=count(~first & second), third=count(~first & ~second & third),
                missed=count(missed), repairCover=int((bad & triple.gather(1, top).any(1)).sum()), routes=routes)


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
    assert torch.equal(r["choice"][:, :3], past("choice")[:, [0, 1, 8]])
    for key in ("anchor", "state", "flat"):
        assert torch.equal(r[key], past(key))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    assert torch.equal(r["top3"], past("order")[:, 8, :3])
    info = stats["diagnosis"]
    assert [info[k] for k in ("first", "second", "third", "missed")] == [93, 23, 23, 46]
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


def package(model, device, get, clocks):
    old = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(last.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(old[k][:, 0, :3], torch.tensor(ref[k])[:, 0, [0, 1, 8]])
    legacy = summary(4, old)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    timing = {k: sum(c[k] for c in clocks) for k in ("n", "first", "more", "infer", "total")}
    timing.update(train=model["trainSeconds"], examples=model["exampleSeconds"], batches=clocks)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, cut=model["cut"], timing=timing,
                calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def save_model(model):
    # 五个消融组沿用同一组随机投影，磁盘上每个投影只保存一份。
    groups = [*model["heads"], model["reviewers"]]
    projections = [h["projection"] for h in groups[0]]
    for group in groups:
        assert [h["projection"] for h in group] == projections
    def compact(group):
        return [{k: v for k, v in h.items() if k != "projection"} for h in group]

    data = dict(model, projections=projections, heads=[compact(g) for g in model["heads"]],
                reviewers=compact(model["reviewers"]))
    NETWORK.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")


def load_model():
    model = json.loads(NETWORK.read_text("utf8"))
    projections = model.pop("projections")
    for group in [*model["heads"], model["reviewers"]]:
        for h, proj in zip(group, projections, strict=True):
            h["projection"] = proj
    return model


def train(models, controllers, prior, gpu):
    # 标签用已发布的四种真实执行和原反例。按旧种子重新生成开场特征，先核对动作完全对应。
    seconds = 0.
    examples = {}
    for lesson in (57, 58, 59):
        report = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
        for batch in (report, report["confirm"]):
            audit = batch["stats"][4]["audit"]
            for i, s in enumerate(batch["seeds"]):
                op, wall = env.inputs(s, False)
                d = env.prev.forecasts(models[i], controllers, op, wall, gpu, expand=env.expand)
                scenes = combine(d, extra(models[i], controllers, op, wall, gpu))
                visible = {k: v[4*N:5*N] for k, v in scenes.items()}
                op, wall = env.inputs(s, True)
                start = perf_counter()
                row = {k: torch.tensor(audit[k][i*N:(i+1)*N]) for k in
                       ("pool", "same", "test", "normal", "caps", "state", "four_strict", "proof")}
                torch.testing.assert_close(row.pop("pool"), visible["pool"], rtol=0., atol=1e-5)
                strict, proof = row.pop("four_strict"), row.pop("proof")
                examples[s] = example(visible, row, env.lab.opening(op, wall), strict, proof, prior, gpu)
                seconds += perf_counter()-start
    a, b = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, CAL)]
    start = perf_counter()
    model = fit(a, b)
    model.update(trainSeconds=perf_counter()-start, exampleSeconds=seconds, trainSeeds=TRAIN, calibrationSeeds=CAL)
    save_model(model)
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (old, previous, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    clocks = []
    with closing(GPU()) as gpu:
        model = train(models, controllers, (model59, model60), gpu)

        def run(i, s):
            team = models[i]
            op, wall = env.inputs(s, s in OLD)
            original = env.prev.forecasts(team, controllers, op, wall, gpu, expand=env.expand)
            visible = combine(original, extra(team, controllers, op, wall, gpu))
            ref = last.v58.decide(old, previous, visible, prepare(refs, op, wall, visible, gpu))
            ref = last.decide(model60, visible, last.last.decide(model59, visible, ref, s, 2+int(i == 2)))
            clock = dict(seed=s, n=len(wall))
            ranked = decide(model, visible, ref, env.lab.opening(op, wall), gpu, clock)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(clock)
            return grading.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in (
        ("种子 22 · 第二名救回", 22, [26, 16]),
        ("种子 50 · 换错丢掉双胜", 50, [25, 15]),
        ("种子 48 · 门槛挡下改选", 48, [24, 18]),
        ("种子 60 · 保守错过第二名", 60, [6, 19]),
        ("种子 17 · 解在第三名", 17, [9, 11]),
        ("种子 47 · 两个备选各有强项", 47, [23, 19]),
        ("种子 13 · 改选第三名失手", 13, [23, 12]),
        ("种子 7 · 三条都能过限幅", 7, [7, 9]))]
    if demo is None:
        from lesson61 import interactive
        demo = interactive(22, 4, [26, 16], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
