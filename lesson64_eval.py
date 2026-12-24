"""第64课。配对限幅、关键样本重加权及排序置信度的独立验证。"""
from contextlib import closing
import json
from math import comb
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson61_eval as joint
import lesson62_eval as source
import lesson63_eval as prior
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson64_value import POLICIES, calibrate, decide, draw, fit, menu, paired, pressure, select3

OLD, N = env.OLD, env.N
TRAIN = joint.TEST+joint.CHECK
SCALE = last.TEST+last.CHECK
CAL = source.TEST+source.CHECK
HISTORY = prior.TEST+prior.CHECK
TEST = (64101, 64102, 64103)
CHECK = (64201, 64202, 64203)
NETWORK = RUNS/"lesson64_value.json"
REPORT = RUNS/"lesson64.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "nets", "votes", "proposal", "spread", "confidence", "bin",
          "accepted", "randomAccept", "priorValues")


def random_control(diff, offered, accepted, score):
    """等额随机达到或超过学习组净胜数的精确概率。每区块只用抽签名额和三种结果的个数。"""
    distribution = {0: 1.}
    expected = 0.
    for effect, allowed, flags in zip(diff.split(N), offered.split(N), accepted.split(N), strict=True):
        effect = effect[allowed]
        expected += float(effect.sum())*int(flags.sum())/max(1, len(effect))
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
    return expected, sum(p for j, p in distribution.items() if j >= score)


def diagnosis(d, normal, cap):
    n = torch.arange(len(cap))
    official = d["fault"] == 1
    choice, top = d["choice"], d["top5"]
    valid = torch.arange(9) < (8+(d["state"] == 2))[:, None]
    assert valid.gather(1, top).all()
    won = cap.gather(1, choice)
    first, proposal = won[:, 0], won[:, 8]
    offered = d["proposal"] != 0
    assert torch.equal(d["proposal"], choice[:, 8])

    def count(mask):
        return int((official & mask).sum())

    def change(a, b, mask=official, outcomes=won):
        left, right = outcomes[:, a], outcomes[:, b]
        return dict(switched=int(((choice[:, a] != choice[:, b]) & mask).sum()),
                    saved=int((~left & right & mask).sum()), spoiled=int((left & ~right & mask).sum()))

    routes = []
    for j, result in enumerate(won.T):
        step = change(0, j)
        routes.append(dict(changed=step["switched"], picked=count(result), saved=step["saved"],
                           spoiled=step["spoiled"], net=step["saved"]-step["spoiled"]))

    groups = []
    for i in range(4):
        mask = official & (d["bin"] == i)
        flipped = mask & (proposal != first)
        groups.append(dict(n=int(mask.sum()), **change(0, 8, mask), accepted=int((mask & d["accepted"]).sum()),
                           confidence=float(d["confidence"][flipped].mean()) if flipped.any() else None))
    expected, tail = random_control((proposal.int()-first.int())*official, offered, d["accepted"], routes[10]["net"])
    discordant = official & (proposal != first)
    assert not (discordant & ~offered).any()

    def brier(field):
        return float((d[field][discordant]-proposal[discordant].float()).square().mean()) if discordant.any() else None

    detail = dict(proposed=count(offered), accepted=count(d["accepted"]), randomAccepted=count(d["randomAccept"]),
                  randomExpected=count(first)+expected, randomTail=tail, bins=groups,
                  flips=count(discordant), voteBrier=brier("votes"), confidenceBrier=brier("confidence"),
                  retained=change(0, 8, official & d["accepted"]), rejected=change(0, 8, official & ~d["accepted"]))
    # 上课第7与第8组的固定分歧对，复查原赢家是否被各版本的单项分排在前面。
    i, j = [(top == c[:, None]).int().argmax(1) for c in (choice[:, 2], choice[:, 3])]
    assert torch.equal(top[n, i], choice[:, 2]) and torch.equal(top[n, j], choice[:, 3])
    lost = official & won[:, 2] & ~won[:, 3]
    saved = official & ~won[:, 2] & won[:, 3]
    prior = d["priorValues"][:, :, 1]
    gaps = [prior[n, j]-prior[n, i]]
    gaps.extend(score[n, j+1]-score[n, i+1] for score in d["nets"].unbind(1))
    pairs = [dict(wrong=int((lost & (gap > 0)).sum()), right=int((saved & (gap > 0)).sum()),
                  lostTies=int((lost & (gap == 0)).sum()), savedTies=int((saved & (gap == 0)).sum()))
             for gap in gaps]
    five = cap.gather(1, top).any(1)
    return dict(n=int(official.sum()), available=count((cap & valid).any(1)), first=count(first), five=count(five),
                withFallback=count(five | first), routes=routes, prior=change(2, 3), pairs=pairs, key=change(5, 6),
                labels=change(6, 7), repeat=change(7, 8), gate=change(8, 10), matched=change(9, 10),
                vsPrior=change(4, 10), vsBase=change(7, 10), reliability=detail,
                normalGate=change(8, 10, torch.ones_like(official), normal.gather(1, choice)))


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
    assert torch.equal(r["choice"][:, :5], past("choice")[:, [0, 1, 7, 8, 9]])
    for k in ("anchor", "state", "flat", "top5"):
        assert torch.equal(r[k], past(k))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    info = stats["diagnosis"]
    errors = dict(lost=info["prior"]["spoiled"], wrong=info["pairs"][0]["wrong"])
    assert errors == {"lost": 18, "wrong": 15}
    fields = FIELDS+("choice", "fault", "order", "state", "four_strict", "proof")
    return dict(**stats, seeds=HISTORY, errors=errors, audit={k: d[k].tolist() for k in fields})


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


def benchmark(model, previous, visible, ref, opened, gpu, seed, ranked):
    """独立重复三次，取追加计算用时居中的整轮。"""
    rows = []
    for _ in range(3):
        clock = dict(seed=seed, n=len(visible["pool"]))
        again = decide(model, previous, visible, ref, opened, gpu, seed, clock)
        for key in again:
            assert torch.equal(again[key], ranked[key]), (seed, key)
        rows.append(clock)
    return dict(**sorted(rows, key=lambda x: x["total"])[1], repeats=rows)


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    fields = ("n", "base", "more", "gate", "total", "previous")
    totals = {k: sum(c[k] for c in clocks) for k in fields}
    rates = []
    for batches, measures in (([first], clocks[:3]), ([second], clocks[3:]), ([first, second], clocks)):
        def score(i):
            return sum(b["diagnosis"]["routes"][i]["picked"] for b in batches)

        t = {k: sum(c[k] for c in measures) for k in fields}
        net = score(10)-score(7)
        repeated = score(8)-score(7)
        guard = score(10)-score(8)
        rates.append(dict(seconds=t["total"], net=net, perSecond=net/t["total"],
                          repeatNet=repeated, repeatRate=repeated/t["more"], repeatSeconds=t["more"],
                          gateNet=guard, gateRate=guard/t["gate"], gateSeconds=t["gate"],
                          vsPrior=score(10)-score(4), vsPriorTime=t["base"]+t["total"]-t["previous"]))
    return dict(**totals, train=model["trainSeconds"], examples=model["exampleSeconds"],
                teacher=model["teacherSeconds"], batches=clocks, rates=rates)


def package(model, device, get, clocks):
    legacy_data = env.join([get(i, s) for i, s in enumerate(OLD)])
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(legacy_data[k][:, 0, :5], torch.tensor(ref[k])[:, 0, [0, 1, 7, 8, 9]])
    legacy = summary(4, legacy_data)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, timing=timing(model, clocks, first, second),
                scaleSeeds=SCALE, training=model["training"], calibration=model["calibration"], legacy=legacy, history=history, **first,
                confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def training_trials(team, controllers, seed, pool, gpu):
    """历史训练场景追加三轮独立限幅，同行共享推力比例。只在封存后的旧场景执行。"""
    op, wall = env.inputs(seed, True)
    gen = torch.Generator().manual_seed(64000000+seed)
    ratios = .35+.35*torch.rand(N, 3, generator=gen)
    trial = []
    for ratio in ratios.unbind(1):
        played = env.execute(team, controllers, op, wall, torch.full((N,), 4), pool,
                             ratio, torch.zeros_like(ratio), gpu)
        trial.append(played["strict"])
    return ratios, torch.stack(trial, 2)


def training_data(seed, visible, ref, audit, gpu, trials=None):
    """训练配对用历史执行时的已知推力。校准和推理的预演比例仅从开场生成。"""
    torch.testing.assert_close(ref["pool"], audit["pool"], atol=1e-5, rtol=0.)
    routes = menu(ref)
    pool = select3(ref["pool"], routes)
    op, wall = env.inputs(seed, True)
    normal, cap = audit["four_strict"][:, :2].unbind(1)
    real = cap.gather(1, routes)[:, :, None]
    if seed in CAL:
        ratios = draw(visible["x"])
    else:
        ratios = env.disturbance(N, seed, 1)[1][:, None]
        if trials is not None:
            ratios = torch.cat([ratios, trials[0]], 1)
            real = torch.cat([real, trials[1]], 2)
    stress = pressure(env.lab.opening(op, wall), pool, ratios, gpu)
    x = paired(visible, ref, routes, stress, ratios)
    assert not (real.ne(real[:, :1]) & (routes == 0)[:, :, None]).any()
    return dict(routes=routes, x=x, real=real, normal=normal, cap=cap, ratios=ratios)


def examples(fetch, gpu):
    result = {}
    for lesson in (60, 62, 61):
        previous = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
        for batch in (previous, previous["confirm"]):
            audit = batch["stats"][4]["audit"]
            for i, seed in enumerate(batch["seeds"]):
                row = {k: torch.tensor(audit[k][i*N:(i+1)*N]) for k in ("pool", "four_strict", "order")}
                visible, ref, trials, elapsed = fetch(i, seed)
                assert torch.equal(ref["order"][:, 8, :5], row["order"][:, 8 if lesson == 60 else 2, :5])
                start = perf_counter()
                d = training_data(seed, visible, ref, row, gpu, trials)
                result[seed] = dict(**d, teacher=torch.tensor([elapsed], dtype=torch.double),
                                    seconds=torch.tensor([perf_counter()-start], dtype=torch.double))
    return result


def train(examples):
    data, scale, mapping, check = [env.join([examples[s] for s in seeds])
                                   for seeds in (TRAIN, SCALE, CAL[:3], CAL[3:])]
    start = perf_counter()
    model = fit(data, scale)
    model["calibration"] = calibrate(model["heads"][-1], mapping, check)
    model.update(trainSeconds=perf_counter()-start, trainSeeds=TRAIN, calibrationSeeds=CAL, scaleSeeds=SCALE,
                 teacherSeconds=float(data["teacher"].sum()),
                 exampleSeconds=sum(float(v["seconds"].sum()) for v in (data, scale, mapping, check)),
                 evidence={k: data[k].tolist() for k in ("routes", "real", "ratios")})
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    previous = (prior.load_model(), source.load_model())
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
            start = perf_counter()
            trials = None
            if s in TRAIN:
                pool = select3(visible["pool"], menu(ref))
                trials = training_trials(models[i], controllers, s, pool, gpu)
            return visible, ref, trials, perf_counter()-start

        model = train(examples(fetch, gpu))

        def run(i, s):
            visible, ref, opened = prepare_scene(i, s)
            ranked = decide(model, previous, visible, ref, opened, gpu, s)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(benchmark(model, previous, visible, ref, opened, gpu, s, ranked))
            return grading.exam(models[i], controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("全票也能被拦下 · 24", 24, [7, 10]),
    ("全票放行却改坏 · 184", 184, [25, 16]),
    ("增加训练轮次救回 · 29", 29, [22, 19]),
    ("多次预演选对却被拦 · 38", 38, [22, 22]),
    ("多次预演纠错 · 55", 55, [24, 7]),
    ("放弃正确提议 · 4", 4, [9, 22]),
    ("拒绝错误提议 · 22", 22, [26, 16]),
    ("放行反败为胜 · 56", 56, [25, 18]),
    ("两条路线都失败 · 13", 13, [23, 12]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson64 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
