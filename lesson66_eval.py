"""第66课。旧计划失败预判、针对性救援和动态保护。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson61_eval as joint
import lesson62_eval as source
import lesson64_eval as archive
import lesson65_eval as prior
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
import lesson66_value as value
from lesson66_value import POLICIES, decide

OLD, N = env.OLD, env.N
TRAIN = joint.TEST+joint.CHECK
SCALE = last.TEST+last.CHECK
CAL = source.TEST+source.CHECK
HISTORY = prior.TEST+prior.CHECK
TEST = (66101, 66102, 66103)
CHECK = (66201, 66202, 66203)
NETWORK = RUNS/"lesson66_value.json"
REPORT = RUNS/"lesson66.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "diverse", "risk", "fail", "fragile", "harm", "bothSave", "capSave",
          "rescue", "spoil", "gain", "flatGain", "pooledGain", "safe", "adaptive", "weight")


def diagnosis(d, normal, cap, base):
    mask = d["fault"] == 1
    choice, menu = d["choice"], d["diverse"]
    assert (menu != 0).all() and (menu.sort(1).values.diff(dim=1) != 0).all()
    assert (menu[:, :, None] == d["top5"][:, None]).any(2).all()
    assert (menu < d["counts"][:, 8:9]).all() and (choice[:, 0] == 0).all()
    won = cap.gather(1, choice)
    first = won[:, 0]
    possible = ~first & cap.gather(1, menu).any(1)
    high = d["fail"] > base
    fragile = normal[:, 0] & ~first
    both = ~normal[:, 0] & ~first

    def count(flag):
        return int((mask & flag).sum())

    def result(j):
        win = cap.gather(1, j[:, None])[:, 0]
        saved, spoiled = count(~first & win), count(first & ~win)
        return dict(changed=count(j != 0), picked=count(win), saved=saved, spoiled=spoiled, net=saved-spoiled,
                    savedBoth=count(both & win), savedFragile=count(fragile & win))

    def versus(i, j):
        a, b = won[:, i], won[:, j]
        return dict(switched=count(choice[:, i] != choice[:, j]), saved=count(~a & b), spoiled=count(a & ~b))

    def error(p, truth, on):
        return float((p[on]-truth[on].float()).square().mean()) if on.any() else None

    # 事后数量对照。每批只在正式限幅题上让固定保护按得分改同样多次，不能当作现场策略。
    matched = torch.zeros_like(choice[:, 0])
    for row in torch.arange(len(choice)).split(3*N):
        selected = row[mask[row]]
        k = int((choice[selected, 8] != 0).sum())
        rank, pos = d["safe"][selected].gather(1, menu[selected]).max(1)
        take = rank.argsort(descending=True, stable=True)[:k]
        matched[selected[take]] = menu[selected[take], pos[take]]
    winner = cap.gather(1, menu)
    pool = d["pooledGain"].gather(1, menu).argmax(1)
    split = d["gain"].gather(1, menu).argmax(1)
    n = torch.arange(len(choice))
    # 仅在判卷时查明失败类型，比较只按救援率选路的结果，不计入策略成绩。
    likely = d["rescue"].gather(1, menu).argmax(1)
    truth = torch.where(normal[:, :1], d["capSave"], d["bothSave"])
    informed = truth.gather(1, menu).argmax(1)
    picked = won[:, 8]
    missed = possible & ~picked
    stay = choice[:, 8] == 0
    final = choice[:, 8]
    bins = []
    for lo, hi in ((0., .50), (.50, .70), (.70, .85), (.85, 1.)):
        sel = mask & (d["fail"] >= lo) & ((d["fail"] < hi) if hi < 1. else True)
        bins.append(dict(low=lo, high=hi, n=int(sel.sum()), predicted=float(d["fail"][sel].mean()) if sel.any() else None,
                         failed=count(sel & ~first), possible=count(sel & possible), rescued=count(sel & ~first & picked)))
    return dict(bins=bins, n=int(mask.sum()), first=count(first), possible=count(possible), high=count(possible & high),
                both=count(possible & both), fragile=count(possible & fragile), failures=count(~first),
                flagged=count(high), correct=count(high & ~first), riskBrier=error(d["fail"], ~first, mask),
                baseBrier=error(torch.full_like(d["fail"], base), ~first, mask),
                causeBrier=error(d["fragile"], fragile, mask & ~first),
                routes=[result(j) for j in choice.T], matched=result(matched),
                pooledTop=count(possible & winner[n, pool]), splitTop=count(possible & winner[n, split]),
                rescueTop=count(possible & winner[n, likely]), informedTop=count(possible & winner[n, informed]),
                single=count(possible & (winner.sum(1) == 1)),
                noOption=count((final != 0) & ~first & ~possible),
                onPossible=count((final != 0) & possible), onOldWin=count((final != 0) & first),
                forecast=versus(4, 5), specialize=versus(5, 6), protect=versus(6, 8),
                dynamic=versus(7, 8), vsPrior=versus(3, 8),
                missed=dict(noGain=count(missed & stay & (choice[:, 6] == 0)),
                            veto=count(missed & stay & (choice[:, 6] != 0)),
                            vetoWinner=count(missed & stay & won[:, 6]), wrong=count(missed & ~stay)),
                backup=[count(final == j) for j in menu.T])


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
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 7, 10]])
    for k in ("anchor", "state", "flat", "top5", "diverse"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d, base)
    info = stats["diagnosis"]
    assert (info["possible"], info["routes"][3]["saved"]) == (67, 1)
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
        rows.append(clock)
    return dict(**sorted(rows, key=lambda x: x["total"])[1], repeats=rows)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    fields = ("n", "base", "infer", "guard", "total")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(8)-score(3)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"] if t["total"] > 0 else None,
                          base=t["base"], final=t["base"]+t["total"]))
    return dict(**totals, train=model["trainSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 7, 10]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]), model["baseFail"])
    first, second = report(TEST, get, model["baseFail"]), report(CHECK, get, model["baseFail"])
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second),
                baseFail=model["baseFail"], scaleSeeds=SCALE, training=model["training"], calibration=model["calibration"], legacy=legacy, history=history, **first,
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
    previous = (archive.load_model(), prior.load_model())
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
                routes, ratios, real = [torch.tensor(previous[0]["evidence"][k][row])
                                        for k in ("routes", "ratios", "real")]
                assert torch.equal(value.trials.menu(ref), routes)
                trials = ratios[:, 1:], real[:, :, 1:]
            return visible, ref, trials, 0.

        model = train(archive.examples(fetch, gpu), previous)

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
    ("危险时改选第三名 · 13", 13, [23, 12]),
    ("仅限幅失败获救 · 38", 38, [22, 22]),
    ("出手仍未能救回 · 68", 68, [8, 12]),
    ("分类选对却被拦下 · 29", 29, [22, 19]),
    ("分类反而选错 · 56", 56, [25, 18]),
    ("保护保住旧胜 · 24", 24, [7, 10]),
    ("错过上课的救援 · 79", 79, [25, 24]),
    ("低估旧计划风险 · 1", 1, [6, 7]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson66 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
