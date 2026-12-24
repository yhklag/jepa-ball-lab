"""第55课。先封存八条指令的排序，再执行正式故障，最后复查假想反例是否成立。"""
from contextlib import closing
import json

import torch

import lesson54_eval as base
from experiment import RUNS
from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson50_world import FAULTS
from lesson55_value import POLICIES, decide, fit, protect
from lesson55_world import CHECK, IDS, TEST, env, pressure

TRAIN, CAL, OLD, N = env.TRAIN, env.CAL, env.OLD, env.N
HISTORY = env.TEST+env.CHECK
REPORT = RUNS/"lesson55.json"
NETWORK = RUNS/"lesson55_value.json"


def train(old, get):
    data, cal = [env.join([get(i, s) for i, s in enumerate(seeds)]) for seeds in (TRAIN, CAL)]
    model = fit(data, cal)
    planned = decide(model, old, cal["x"], cal["stress"])
    best = protect(cal, planned["scores"][:, 6])
    model.update(trainSeeds=TRAIN, calibrationSeeds=CAL, protection=best, margin=best["margin"])
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def rank(model, old, visible, stress):
    return dict(pool=visible["pool"][:, IDS], **decide(model, old, visible["x"][:, IDS], stress))


@torch.no_grad()
def verify_stress(models, controllers, seed, ranked, gpu):
    """事后把各审查员为原首选找到的反例同时施给原计划和修正计划。"""
    op, wall = env.inputs(seed, True)
    pause = slice(4*N, 5*N)
    rows = torch.arange(N)
    before = ranked["choice"][pause, 4]
    outcome = []
    for k in (0, 1):
        after = ranked["choice"][pause, 5+k]
        test = ranked["stress"][pause, k][rows, before]
        pair = ranked["pool"][pause][rows[:, None], torch.stack([before, after], 1)]
        y = env.execute(models, controllers, op, wall, torch.full((N,), 4), pair, test[:, 0], test[:, 1], gpu)
        outcome.append(y["strict"])
    return torch.stack(outcome, 1)


def count(d, i, branch, mask, pause):
    row = base._counts(d, i, branch, mask)
    if pause:
        y = d["all_strict"][mask, branch]
        sorted_y = y.gather(1, d["order"][mask, i])
        top = sorted_y[:, :3].sum(0).tolist()
        assert row["strict"] == top[0]
        row.update(available=int(y.any(1).sum()), top=top, picked=top[0])
    return row


def common(both, j):
    available = both.any(1)
    new = available & ~both[:, :7].any(1)
    won = both[torch.arange(len(j)), j]
    return dict(possible=int(available.sum()), picked=int(won.sum()), created=int(new.sum()),
                used=int((new & won).sum()))


def summary(w, d):
    rows = []
    pause = w == 4
    cap = d["fault"] == 1
    for i in range(len(POLICIES)):
        clean = count(d, i, 0, slice(None), pause)
        choice = d["choice"][:, i]
        rows.append(dict(clean=clean, shock=count(d, i, 1, d["fault"] != 0, pause),
                         byFault=[count(d, i, 1, d["fault"] == f, pause) for f in (1, 2, 3)],
                         change=int((choice != 0).sum()), loss45=clean["lost"], gain45=clean["gained"],
                         veto=int((choice != d["choice"][:, 6]).sum()) if i == 7 else 0,
                         added=int((choice[cap] == 7).sum()),
                         common=common(d["all_strict"][cap].all(1), choice[cap]) if pause else None))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit")
    if pause:
        keys += ("all_strict", "all_hit", "four_strict", "four_hit", "pool", "scores", "order",
                 "joint", "triple", "allFour", "minimum", "product", "gain", "loss", "net", "stress")
    return dict(world=w, n=len(d["fault"]), rows=rows, audit={k: d[k].tolist() for k in keys})


def errors(d):
    normal, cap, dead, turn = d["four_strict"].unbind(1)
    both = normal & cap
    triple = both & turn
    outcomes = dict(joint=both, minimum=both, product=both, triple=triple, allFour=triple & dead)
    return {k: float((d[k].double()-label.double()).square().mean()) for k, label in outcomes.items()}


def changes(before, after, a, b):
    return dict(changed=int((a != b).sum()), saved=int((after & ~before).sum()), lost=int((before & ~after).sum()))


def review(d, proof, k):
    n = torch.arange(len(proof))
    a, b = d["choice"][:, 4], d["choice"][:, 5+k]
    cap = d["fault"] == 1
    both = d["all_strict"].all(1)
    verdict = changes(both[n, a][cap], both[n, b][cap], a[cap], b[cap])
    old, new = proof[:, k].unbind(1)
    normal = d["all_strict"][n, 0, a]
    refuted = normal & ~old
    return dict(**verdict, challenge=changes(old, new, a, b), refuted=int(refuted.sum()),
                normalWins=int(normal.sum()), repaired=int((refuted & new).sum()))


def diagnose(d):
    """用同一套动作、输入和融合权重替换概率项，另查改道信号是否自洽。"""
    cap = d["fault"] == 1
    both = d["all_strict"][cap].all(1)
    controls = {}
    for key in ("minimum", "product", "joint"):
        score = .45*d["scores"][cap, 1]+.55*d[key][cap]
        controls[key] = common(both, score.argmax(1))
    j = d["choice"][:, 4]
    negative = (j != 0) & (d["net"][torch.arange(len(j)), j] < 0)
    implied = d["joint"][:, :1]+d["net"]
    selected = d["four_strict"][:, :2].all(1)
    return dict(controls=controls, candidates=implied.numel(),
                aboveMin=int((d["joint"] > d["minimum"]).sum()),
                outside=int(((implied < 0) | (implied > 1)).sum()),
                switched=int((j != 0).sum()), negative=int(negative.sum()),
                negativeEffect=changes(selected[negative, 0], selected[negative, j[negative]],
                                       torch.zeros_like(j[negative]), j[negative]))


def report(seeds, get, verify):
    d = env.join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            proof = torch.cat([verify(i, s) for i, s in enumerate(seeds)])
            checks = errors(g)
            diagnostics = diagnose(g)
            reviews = [review(g, proof, k) for k in (0, 1)]
            groups[-1]["audit"]["challenged"] = proof.tolist()
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], calibration=checks, reviews=reviews,
                diagnostics=diagnostics)


def previous(get):
    """只给排序器看第54课冻结的原始特征，原始执行结果用于事后计分。"""
    history = json.loads(base.REPORT.read_text("utf8"))
    tracks = []
    for b in (history, history["confirm"]):
        audit = b["stats"][4]["audit"]
        d = env.join([get(i, s) for i, s in enumerate(b["seeds"])])
        torch.testing.assert_close(d["pool"], torch.tensor(audit["pool"])[:, IDS], rtol=0, atol=1e-5)
        assert torch.equal(torch.tensor(IDS)[d["choice"][:, 1]], torch.tensor(audit["choice"])[:, 6])
        cap = torch.tensor(audit["fault"]) == 1
        actual = torch.tensor(audit["all_strict"])[cap][:, :, IDS]
        tracks.append(dict(choice=d["choice"][cap], both=actual.all(1), order=d["order"][cap],
                           minimum=d["minimum"][cap], product=d["product"][cap]))
    data = env.join(tracks)
    both = data["both"]
    new = both[:, -1] & ~both[:, :7].any(1)
    results = [common(both, j) for j in data["choice"].unbind(1)]
    assert (results[1]["created"], results[1]["used"]) == (12, 2)
    return dict(prior=results, priorOrder=data["order"][new].tolist(),
                priorAudit={k: v.tolist() for k, v in data.items() if k != "order"})


def package(model, device, get, verify, prior):
    history = env.join([get(i, s) for i, s in enumerate(OLD)])
    ref = json.loads(base.REPORT.read_text("utf8"))["legacy"]["audit"]
    for k in ("hit", "kind", "strict"):
        assert torch.equal(history[k][:, 0, :3], torch.tensor(ref[k])[:, 0, [0, 6, 7]])
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, candidateIds=IDS, device=device, n=N,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, margin=model["margin"],
                legacy=summary(4, history), **prior, **report(TEST, get, verify), confirm=report(CHECK, get, verify))


@torch.no_grad()
def evaluate():
    models, controllers = teams(), env.frozen()
    old = json.loads(base.NETWORK.read_text("utf8"))
    with closing(GPU()) as gpu:
        def examples(i, s):
            team = models[i % len(models)]
            op, wall = env.inputs(s, True)
            d = env.prev.forecasts(team, controllers, op, wall, gpu)
            first = env.four(team, controllers, s, d["pool"], gpu)["strict"]

            def eighth(fields, trace, pool, card):
                return env.expand(fields, trace, pool, card)[:, [0, 8]]

            more = env.prev.forecasts(team, controllers, op, wall, gpu, expand=eighth)
            assert torch.equal(more["pool"][:, 0], d["pool"][:, 0])
            extra = more["pool"][:, 1:]
            last = env.four(team, controllers, s, extra, gpu)["strict"]
            data = dict(x=torch.cat([d["x"], more["x"][:, 1:]], 1), strict=torch.cat([first, last], 2))
            if s in CAL:
                data["stress"] = pressure(s, torch.cat([d["pool"], extra], 1), gpu)
            return data

        model = train(old, examples)

        def get(i, s):
            op, wall = env.inputs(s, s in OLD)
            d = env.prev.forecasts(models[i], controllers, op, wall, gpu, expand=env.expand)
            if s in HISTORY:
                d = {k: v[4*N:5*N] for k, v in d.items()}
            return rank(model, old, d, pressure(s, d["pool"][:, IDS], gpu))

        prior = previous(get)
        proofs = {}

        def run(i, s):
            r = get(i, s)
            result = base.grade(models[i], controllers, s, r, gpu)
            if s not in OLD:
                proofs[s] = verify_stress(models[i], controllers, s, r, gpu)
            return result

        return package(model, gpu.device, run, lambda i, s: proofs.pop(s), prior)


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=f) for name, s, g, f in (
        ("种子 119 · 正常", 119, [6, 25], 0),
        ("种子 119 · 限幅", 119, [6, 25], 1),
        ("唯一的新共同解", 171, [23, 13], 1),
        ("净收益组纠正初选", 71, [9, 15], 1),
        ("审查改坏", 153, [7, 8], 1),
        ("固定与主动分歧", 184, [25, 16], 1),
        ("共同解落选", 50, [25, 15], 1),
        ("两种条件无交集", 75, [23, 11], 1))]
    if demo is None:
        from lesson55 import interactive
        demo = interactive(119, 4, [6, 25], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
