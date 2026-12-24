"""第65课。多方案联合纠错、决策价值分解与排名复核。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson61_eval as joint
import lesson62_eval as source
import lesson64_eval as prior
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
import lesson65_value as value
from lesson65_value import POLICIES, decide

OLD, N = env.OLD, env.N
TRAIN = joint.TEST+joint.CHECK
SCALE = last.TEST+last.CHECK
CAL = source.TEST+source.CHECK
HISTORY = prior.TEST+prior.CHECK
TEST = (65101, 65102, 65103)
CHECK = (65201, 65202, 65203)
NETWORK = RUNS/"lesson65_value.json"
REPORT = RUNS/"lesson65.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "proposal", "prior", "fixed", "diverse", "direct", "flip", "win",
          "net", "risk", "utility")


def diagnosis(d, normal, cap):
    official = d["fault"] == 1
    choice, top = d["choice"], d["top5"]
    fixed, diverse = d["fixed"], d["diverse"]
    valid = torch.arange(9) < (8+(d["state"] == 2))[:, None]
    assert valid.gather(1, top).all() and torch.equal(fixed[:, 0], diverse[:, 0])
    for menu in (fixed, diverse):
        assert (menu != 0).all() and (menu.sort(1).values.diff(dim=1) != 0).all()
        assert (menu[:, :, None] == top[:, None]).any(2).all()
    assert torch.equal(choice[:, 2], d["proposal"])
    won = cap.gather(1, choice)
    old = won[:, 0]
    binary = old | won[:, 2]
    five = cap.gather(1, top).any(1)
    lost = (five | old) & ~binary

    def count(mask):
        return int((mask & official).sum())

    def cover(menu):
        return old | cap.gather(1, menu).any(1)

    def change(i, j, mask=official, outcomes=won):
        a, b = outcomes[:, i], outcomes[:, j]
        return dict(switched=int((mask & (choice[:, i] != choice[:, j])).sum()),
                    saved=int((mask & ~a & b).sum()), spoiled=int((mask & a & ~b).sum()))

    routes = []
    for i, passed in enumerate(won.T):
        step = change(0, i)
        routes.append(dict(changed=step["switched"], picked=count(passed), saved=step["saved"],
                           spoiled=step["spoiled"], net=step["saved"]-step["spoiled"]))
    backups = []
    for j in (1, 2):
        use = official & (choice[:, 10] == diverse[:, j])
        backups.append(dict(n=int(use.sum()), fromZero=int((use & (choice[:, 8] == 0)).sum()),
                            **change(8, 10, use)))
    assert sum(a["n"] for a in backups) == change(8, 10)["switched"]

    # 固定相同的非零路线，诊断两个概率，不让换名单改变误差分母。
    def errors(menu):
        other = cap.gather(1, menu)[official]
        changed = other != old[official, None]
        delta = other.float()-old[official, None].float()
        p, q, net, direct = [d[k].gather(1, menu)[official] for k in ("flip", "win", "net", "direct")]
        return dict(n=changed.numel(), flips=int(changed.sum()), wins=int(other[changed].sum()),
                    flipBrier=float((p-changed.float()).square().mean()),
                    winBrier=float((q[changed]-other[changed].float()).square().mean()) if changed.any() else None,
                    directMSE=float((direct-delta).square().mean()), netMSE=float((net-delta).square().mean()))

    f, g = cover(fixed), cover(diverse)
    held = lost & g & (choice[:, 10] == 0)
    # 只对已丢失且在互补名单中重新出现的赢家追责；零收益时按约定保留旧计划。
    missed = dict(omitted=count(lost & ~g), notPositive=count(held & (choice[:, 7] == 0)),
                  vetoed=count(held & (choice[:, 7] != 0)), vetoedWinner=count(held & won[:, 7]),
                  other=count(lost & g & (choice[:, 10] != 0) & ~won[:, 10]))
    return dict(n=int(official.sum()), available=count((cap & valid).any(1)), first=count(old), five=count(five),
                withFallback=count(five | old), binary=count(binary), one=count(cover(fixed[:, :1])),
                fixed=count(f), diverse=count(g), lost=count(lost), fixedFound=count(lost & f),
                diverseFound=count(lost & g), recovered=count(lost & won[:, 10]), missed=missed, routes=routes, backups=backups,
                fixedOnly=count(f & ~g), diverseOnly=count(g & ~f), menuChanged=count(
                    (fixed.sort(1).values != diverse.sort(1).values).any(1)),
                missedWithoutProposal=count(lost & (choice[:, 2] == 0)), probability=errors(diverse),
                directMenu=change(4, 5), splitFixed=change(4, 6), splitDiverse=change(5, 7),
                splitMenu=change(6, 7), guard=change(7, 10), switching=change(8, 10),
                guardMenu=change(9, 10), vsPrior=change(3, 10),
                normalSwitch=change(8, 10, torch.ones_like(official), normal.gather(1, choice)))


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
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 8, 10]])
    for k in ("anchor", "state", "flat", "top5"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    assert (info["withFallback"], info["binary"], info["lost"]) == (149, 92, 57)
    assert info["fixedFound"] == 46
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
    if pause:
        # 0组只执行旧计划，8组只审核一条挑战路线。排序尾部仅用于保持张量形状。
        for i, k in ((0, 1), (8, 2)):
            row = rows[i]
            for item in (row["clean"], row["shock"], *row["byFault"]):
                item["top"][k:] = [None]*(3-k)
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
    """独立重复三次，取追加计算用时居中的整轮。"""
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
    fields = ("n", "base", "menu", "infer", "guard", "oldGate", "total")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(10)-score(3)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"] if t["total"] > 0 else None,
                          base=t["base"], final=t["base"]+t["total"]))
    return dict(**totals, train=model["trainSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 8, 10]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second),
                scaleSeeds=SCALE, training=model["training"], calibration=model["calibration"], legacy=legacy, history=history, **first,
                confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def train(examples, previous):
    train, scale, check = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, SCALE, CAL)]
    start = perf_counter()
    model = value.fit(train, scale)
    model["calibration"] = value.calibrate(model, previous, check)
    model.update(trainSeconds=perf_counter()-start, trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    previous = prior.load_model()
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
            trials = None
            if s in TRAIN:
                row = slice(TRAIN.index(s)*N, (TRAIN.index(s)+1)*N)
                routes, ratios, real = [torch.tensor(previous["evidence"][k][row])
                                        for k in ("routes", "ratios", "real")]
                assert torch.equal(value.prior.menu(ref), routes)
                trials = ratios[:, 1:], real[:, :, 1:]
            return visible, ref, trials, 0.

        model = train(prior.examples(fetch, gpu), previous)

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
    ("第二名补位获胜 · 79", 79, [25, 24]),
    ("改选第三名仍失败 · 27", 27, [7, 18]),
    ("第二名未能救回 · 68", 68, [8, 12]),
    ("榜首单独获胜 · 52", 52, [7, 16]),
    ("保住旧胜局 · 24", 24, [7, 10]),
    ("错过正确提议 · 4", 4, [9, 22]),
    ("分解估值纠错 · 55", 55, [24, 7]),
    ("名单有解却排错 · 13", 13, [23, 12]),
    ("第二名被否决 · 17", 17, [9, 11]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson65 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
