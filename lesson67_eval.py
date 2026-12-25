"""第67课。救援机会识别、按需重搜与唯一赢家排序。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson63_eval as second
import lesson62_eval as source
import lesson64_eval as archive
import lesson65_eval as thresholds
import lesson66_eval as prior
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
import lesson67_value as value
from lesson67_value import POLICIES, decide

OLD, N = env.OLD, env.N
TRAIN = source.TEST+source.CHECK+second.TEST+second.CHECK
SCALE = archive.TEST+archive.CHECK
CAL = thresholds.TEST+thresholds.CHECK
HISTORY = prior.TEST+prior.CHECK
TEST = (67101, 67102, 67103)
CHECK = (67201, 67202, 67203)
NETWORK = RUNS/"lesson67_value.json"
REPORT = RUNS/"lesson67.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "diverse", "valid", "fail", "keep", "chance", "outside", "dead",
          "priority", "reopen", "localWin", "localSolo", "fullWin", "fullSolo", "harm", "risk",
          "fullStress", "value")


def diagnosis(d, normal, cap, base):
    mask = d["fault"] == 1
    choice = d["choice"]
    assert (choice[:, 0] == 0).all() and (choice < d["counts"]).all()
    assert torch.equal(d["valid"], 8+(d["state"] == 2).long())
    local, full = value.masks(d["diverse"], d["valid"])
    first, possible, extra, dead = value.events(cap, local, full).unbind(1)
    single = possible & ((cap & local).sum(1) == 1)
    unique = ~first & ((cap & full).sum(1) == 1)
    seen = torch.where(d["reopen"][:, None], full, local)
    one = ~first & ((cap & seen).sum(1) == 1)
    rows = torch.arange(len(cap))

    def count(flag):
        return int((mask & flag).sum())

    def result(j):
        win = cap[rows, j]
        saved, spoiled = count(~first & win), count(first & ~win)
        change = j != 0
        return dict(changed=count(change), picked=count(win), saved=saved, spoiled=spoiled, net=saved-spoiled,
                    inside=count(possible & win), sole=count(single & win & local[rows, j]), singleWon=count(single & win), extra=count(extra & win),
                    unique=count(unique & win), onPossible=count(possible & change),
                    onDead=count(dead & change), onWin=count(first & change),
                    onExtra=count(extra & change), outsideChoice=count(change & ~local[rows, j]))

    # 匹配每批机会组的出手数。等量检查只能在整批完成后使用，不参与执行。
    matched = torch.zeros_like(choice[:, 0])
    local_pick = d["localWin"].masked_fill(~local, -torch.inf).argmax(1)
    for row in rows.split(3*N):
        selected = row[mask[row]]
        k = int((choice[selected, 4] != 0).sum())
        ids = selected[d["fail"][selected].argsort(descending=True, stable=True)[:k]]
        matched[ids] = local_pick[ids]
    won = cap.gather(1, choice)
    expand = d["reopen"]
    assert (choice[:, 6].ne(0) == choice[:, 7].ne(0)).all()
    assert not ((choice[:, 8] != 0) & (choice[:, 7] == 0)).any()
    assert torch.equal(choice[expand, 6], choice[expand, 5])
    assert torch.equal(choice[~expand, 6], choice[~expand, 4])

    def delta(i, j):
        a, b = won[:, i], won[:, j]
        return dict(switched=count(choice[:, i] != choice[:, j]), saved=count(~a & b), spoiled=count(a & ~b))

    def brier(v):
        return float(((v-possible.float())[mask]**2).mean())

    # 仅在事后锁定唯一赢家题，强制选一条非零路线，单独检查排序能力。
    win = torch.where(expand[:, None], d["fullWin"], d["localWin"])
    solo = torch.where(expand[:, None], d["fullSolo"], d["localSolo"])

    def forced(score):
        pick = score.masked_fill(~seen, -torch.inf).argmax(1)
        return count(one & cap[rows, pick])

    eligible = possible | (expand & extra)
    final = won[:, 8]
    no_attempt = choice[:, 7] == 0
    blocked = ~no_attempt & (choice[:, 8] == 0)
    return dict(n=int(mask.sum()), first=count(first), possible=count(possible), single=count(single),
                extra=count(extra), dead=count(dead), available=count(~dead), fullSingle=count(unique),
                opened=count(expand), found=count(expand & extra), added=count(expand & extra & final),
                outsideBelow=count(extra & expand & no_attempt), outsideVeto=count(extra & expand & blocked),
                outsideVetoWinner=count(extra & expand & blocked & won[:, 7]),
                outsideWrong=count(extra & expand & (choice[:, 8] != 0) & ~final),
                menuAvailable=count(first | eligible), selectedSingle=count(one), activeSingle=count(one & ~no_attempt),
                baselineTop=forced(win), soloTop=forced(solo), blendedTop=forced(win+solo),
                baselineSingle=count(one & won[:, 6]), blendedSingle=count(one & won[:, 7]),
                chanceBrier=brier(d["chance"]), baseBrier=brier(torch.full_like(d["chance"], base)),
                routes=[result(j) for j in choice.T], matched=result(matched),
                forecast=delta(3, 4), search=delta(4, 6), vsAll=delta(5, 6),
                specialize=delta(6, 7), guard=delta(7, 8), vsPrior=delta(2, 8),
                missed=dict(closed=count(extra & ~expand), below=count(eligible & no_attempt),
                            veto=count(eligible & blocked), vetoWinner=count(eligible & blocked & won[:, 7]),
                            wrong=count(eligible & ~final & (choice[:, 8] != 0))))


def diagnose(d, base):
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
    detail = diagnosis(d, normal, cap, base)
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


def replay(previous, r, base):
    parts = [b["stats"][4]["audit"] for b in (previous, previous["confirm"])]

    def past(key):
        return torch.cat([torch.tensor(a[key]) for a in parts])

    for k in ("pool", "test"):
        torch.testing.assert_close(r[k], past(k), rtol=0., atol=1e-5)
    assert torch.equal(r["choice"][:, :3], past("choice")[:, [0, 1, 8]])
    for k in ("anchor", "state", "flat", "top5", "diverse"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d, base)
    info = stats["diagnosis"]
    assert (info["possible"], info["single"], info["extra"], info["routes"][2]["inside"]) == (75, 58, 25, 1)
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
        row = rows[0]
        for item in (row["clean"], row["shock"], *row["byFault"]):
            item["top"][1:] = [None, None]
    keys = ("truth", "fault", "choice", "strict", "kind", "hit", "state")
    if pause:
        keys += FIELDS+("scores", "order", "all_strict", "all_hit", "four_strict", "four_hit")
        if "proof" in d:
            keys += ("proof",)
    return dict(world=w, n=len(d["fault"]), rows=rows, audit={k: d[k].tolist() for k in keys})


def report(seeds, get, base):
    d = env.join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            detail = diagnose(g, base)
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], **detail)


def benchmark(model, previous, visible, ref, opened, gpu, seed, ranked):
    """独立重复三次，取追加计算用时居中的整轮。"""
    rows = []
    for _ in range(3):
        clock = dict(seed=seed, n=len(visible["pool"]))
        again = decide(model, previous, visible, ref, opened, gpu, clock)
        for key in again:
            assert torch.equal(again[key], ranked[key]), (seed, key)
        # 另起一次全量重搜，只对比八轮压力推演，不计入正式策略的增量成本。
        idx = torch.arange(len(visible["pool"]))
        start = perf_counter()
        all_tests = value.search(opened, again, idx, gpu)
        clock["allSearch"] = perf_counter()-start
        torch.testing.assert_close(all_tests, ranked["fullStress"], rtol=0., atol=1e-5)
        rows.append(clock)
    med = sorted(rows, key=lambda x: x["total"])[1]
    return dict(**med, allMedian=sorted(a["allSearch"] for a in rows)[1],
                opened=int(ranked["reopen"].sum()), repeats=rows)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    fields = ("n", "opened", "base", "infer", "search", "guard", "total", "allMedian")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(8)-score(2)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"] if t["total"] > 0 else None,
                          base=t["base"], final=t["base"]+t["total"]))
    return dict(**totals, train=model["trainSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :3], torch.tensor(ref[k])[:, 0, [0, 1, 8]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]), model["baseChance"])
    first, second = report(TEST, get, model["baseChance"]), report(CHECK, get, model["baseChance"])
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second),
                baseChance=model["baseChance"], scaleSeeds=SCALE, training=model["training"], calibration=model["calibration"], legacy=legacy, history=history, **first,
                confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def train(examples):
    data, scale, check = [env.join([examples[s] for s in seeds]) for seeds in (TRAIN, SCALE, CAL)]
    start = perf_counter()
    model = value.fit(data, scale)
    model["calibration"] = value.calibrate(model, check)
    model.update(trainSeconds=perf_counter()-start, trainSeeds=TRAIN, scaleSeeds=SCALE, calibrationSeeds=CAL)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    previous = ((archive.load_model(), thresholds.load_model()), prior.load_model())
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
        for lesson in (62, 63, 64, 65):
            archive_data = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (archive_data, archive_data["confirm"]):
                audit = batch["stats"][4]["audit"]
                for i, s in enumerate(batch["seeds"]):
                    row = slice(i*N, (i+1)*N)
                    visible, ref, _ = prepare_scene(i, s)
                    visible, ref = [{k: v[4*N:5*N] for k, v in a.items()} for a in (visible, ref)]
                    opened = env.lab.opening(*env.inputs(s, True))
                    old = prior.decide(previous[1], previous[0], visible, ref, opened, gpu)
                    torch.testing.assert_close(old["pool"], torch.tensor(audit["pool"][row]), atol=1e-5, rtol=0.)
                    stress = value.search(opened, old, torch.arange(N), gpu)
                    examples[s] = value.example(visible, old, stress, torch.tensor(audit["four_strict"][row]))

        model = train(examples)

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
    ("唯一赢家纠错 · 170", 170, [26, 22]),
    ("重搜选中名单外路线 · 150", 150, [7, 19]),
    ("重搜后漏掉唯一赢家 · 48", 48, [24, 18]),
    ("错过重搜时机 · 20", 20, [23, 10]),
    ("专项排错后纠正 · 58", 58, [24, 9]),
    ("选对却被保护拦下 · 4", 4, [9, 22]),
    ("保护保住胜局 · 26", 26, [9, 10]),
    ("风险低仍能救回 · 161", 161, [23, 9]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson67 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
