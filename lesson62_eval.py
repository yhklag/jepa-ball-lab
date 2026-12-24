"""第62课。冻结搜索范围、条件收益、偏差修正与退路，再评估两批新题。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson56_eval as grading
import lesson60_eval as last
import lesson61_eval as prior
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson56_world import combine, extra
from lesson57_world import env, prepare
from lesson62_value import POLICIES, decide, example, fit

OLD, N = env.OLD, env.N
TRAIN = tuple(1000*l+j for l in (57, 58) for j in (101, 102, 103, 201, 202, 203))
CAL = last.HISTORY
HISTORY = prior.TEST+prior.CHECK
TEST = (62101, 62102, 62103)
CHECK = (62201, 62202, 62203)
NETWORK = RUNS/"lesson62_value.json"
REPORT = RUNS/"lesson62.json"
FIELDS = ("pool", "counts", "flat", "anchor", "test", "same", "normal", "caps", "rank", "top5",
          "trialRatios", "stress", "uncertainty", "expand", "edge", "proposal", "nets", "raw", "corrected")


def diagnosis(d, normal, cap, bad, triple):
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
    # 同一套固定前五，比对所有停顿开场在限幅分支的实际成绩，不用正式子集调模型。
    truth = torch.stack([y.gather(1, top) for y in (normal, cap, triple)], 2).double()

    def errors(key):
        return (d[key].double()-truth).square().mean((0, 1)).tolist()

    before, after = errors("raw"), errors("corrected")
    # 同局一胜一负的限幅路线，平手计半次，区分平均分变准与顺序变准。
    wins = truth[:, :, 1].bool()
    pairs = wins[:, :, None] & ~wins[:, None, :]

    def compare(key):
        scores = d[key][:, :, 1]
        gaps = (scores[:, :, None]-scores[:, None, :])[pairs]
        return dict(won=int((gaps > 0).sum()), tied=int((gaps == 0).sum()), pairs=len(gaps),
                    bias=float(scores.double().mean()-wins.double().mean()))

    # 固定第7组最高分的非原首选挑战者。检查纠偏对真正接近执行的那一对是否也有效。
    contender = torch.where(d["choice"][:, 7] == base, d["order"][:, 7, 1], d["choice"][:, 7])
    position = (top == contender[:, None]).long().argmax(1)
    assert (top[n, position] == contender).all()
    differing = first != cap[n, contender]

    def duel(key):
        score = d[key][:, :, 1]
        gap = score[:, 0]-score[n, position]
        return dict(won=int((differing & torch.where(first, gap > 0, gap < 0)).sum()),
                    tied=int((differing & (gap == 0)).sum()), pairs=int(differing.sum()))

    def transition(i, j):
        old, new = d["choice"][:, i], d["choice"][:, j]
        return dict(switched=count(old != new), saved=count(~cap[n, old] & cap[n, new]),
                    spoiled=count(cap[n, old] & ~cap[n, new]))

    # 对纠偏引入的限幅损失，比较原选择和新选择的限幅单项分。平分单列。
    old, new = d["choice"][:, 7], d["choice"][:, 8]
    lost = official & cap[n, old] & ~cap[n, new]
    by_cap = d["nets"][:, :, 1]+d["corrected"][:, :, 1]
    earlier = (top == old[:, None]).long().argmax(1)
    later = (top == new[:, None]).long().argmax(1)
    change = (by_cap[n, later]-by_cap[n, earlier])[lost]
    breakdown = dict(capFavoredNew=int((change > 0).sum()), capFavoredOld=int((change < 0).sum()),
                     capTie=int((change == 0).sum()))
    active = d["expand"]
    k = count(active)
    # 同样扩展 k 局，若从正式限幅题中均匀随机选择，期望获胜数可精确求出。
    expected = routes[4]["picked"]+k/int(official.sum())*(routes[5]["picked"]-routes[4]["picked"])
    return dict(n=int(official.sum()), available=count((cap & valid).any(1)), covered=count(covered),
                first=count(first), second=count(~first & second), third=count(~first & ~second & third),
                missed=count(missed), five=count(covered | more), expanded=k, adaptive=count(covered | (active & more)),
                extraPossible=count(more), extraSeen=count(more & active), randomExpected=expected,
                beforeBrier=before[1], afterBrier=after[1], before=before, after=after, routes=routes,
                rawPairs=compare("raw"), correctedPairs=compare("corrected"),
                rawDuel=duel("raw"), correctedDuel=duel("corrected"),
                weighting=transition(6, 7), correction=transition(7, 8), correctionLoss=breakdown,
                safety=transition(8, 9))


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
    assert torch.equal(r["choice"][:, :4], past("choice")[:, [0, 1, 2, 8]])
    for key in ("anchor", "state", "flat"):
        assert torch.equal(r[key], past(key))
    d = dict(**r, fault=past("fault"), four_strict=past("four_strict"), proof=past("proof"))
    stats = diagnose(d)
    assert torch.equal(r["top5"], past("order")[:, 2, :5])
    info = stats["diagnosis"]
    assert [info[k] for k in ("first", "second", "third", "missed")] == [68, 31, 26, 57]
    old = info["routes"][3]
    assert [old[k] for k in ("refused", "wrong", "rescued", "spoiled")] == [51, 5, 1, 6]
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
    previous = json.loads(prior.REPORT.read_text("utf8"))
    ref = previous["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(old[k][:, 0, :4], torch.tensor(ref[k])[:, 0, [0, 1, 2, 8]])
    legacy = summary(4, old)
    history = replay(previous, env.join([get(i % 3, s) for i, s in enumerate(HISTORY)]))
    first, second = report(TEST, get), report(CHECK, get)
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)
    timing = {k: sum(c[k] for c in clocks) for k in ("n", "base", "gate", "more", "infer", "total", "control", "expanded")}
    timing.update(train=model["trainSeconds"], examples=model["exampleSeconds"], batches=clocks)
    return dict(policies=POLICIES, worlds=previous["worlds"], faults=previous["faults"], device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, n=N, cut=model["cut"], timing=timing,
                threshold=model["threshold"], calibration=model["calibration"], legacy=legacy, history=history, **first, confirm=second)


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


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
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    model59, (old, previous, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    model61 = prior.load_model()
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
            ranked = decide(model, model61, visible, ref, env.lab.opening(op, wall), gpu, clock)
            if s in HISTORY:
                return {k: v[4*N:5*N] for k, v in ranked.items()}
            if s not in OLD:
                clocks.append(clock)
            return grading.exam(team, controllers, s, ranked, gpu)

        return package(model, gpu.device, run, clocks)


CASES = (
    ("种子 158 · 第四名换回限幅", 158, [8, 23]),
    ("种子 107 · 扩展反而丢分", 107, [10, 11]),
    ("种子 6 · 没打开的机会", 6, [22, 14]),
    ("种子 42 · 看到了仍选错", 42, [23, 25]),
    ("种子 92 · 权重改变选择", 92, [24, 23]),
    ("种子 22 · 纠偏救回", 22, [26, 16]),
    ("种子 15 · 名单外的退路", 15, [7, 18]),
    ("种子 38 · 退回反而丢分", 38, [24, 9]),
    ("种子 52 · 放弃旧计划", 52, [7, 16]),
)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson62 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
