"""第75课。封存每个现场的两次选择后，按各自的首推和候选编号判卷。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson74_eval as prev
import lesson74_world as world
import lesson75_data as data
import lesson75_world as stage
import lesson75_value as value
from experiment import RUNS
from lesson43_plan import GPU
from lesson44_eval import join
from lesson54_world import N, OLD, inputs, lab, disturbance, frozen
from lesson75_value import POLICIES, take
from lesson75_world import TEST, CHECK

NETWORK = RUNS/"lesson75_value.json"
REPORT = RUNS/"lesson75.json"


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def plan(model, previous, d):
    decision, _ = value.decide(model, previous, d["obs"], d["x"], d["simple"])
    keep = ("action", "probe", "pool", "horizontal", "contact", "location", "anchor", "test")
    return dict(**{k: d[k] for k in keep}, **decision)


@torch.no_grad()
def exam(team, controllers, s, d, trials, gpu):
    legacy = s in OLD
    op, wall = inputs(s, legacy)
    n = len(wall)
    scene = torch.full((n,), 4) if legacy else torch.arange(n)//N
    truth = torch.where(scene == 5, torch.where(wall[:, 3] > 0, 2, 1), scene)
    fault, ratio, angle = disturbance(N, s, 0 if legacy else None)
    f = fault.repeat(n//N)
    pause = torch.where(scene == 4)[0]
    y = {k: torch.zeros(n, 2, len(POLICIES), dtype=dtype) for k, dtype in
         (("strict", torch.bool), ("hit", torch.bool), ("kind", torch.long))}
    outcomes = torch.zeros(n, 2, 2, 9, dtype=torch.bool)
    proof = torch.zeros(n, 2, 9, dtype=torch.bool)
    for a in (0, 1):
        for mode in ([0] if legacy else [0, 1]):
            out = trials[a, mode]
            outcomes[pause, a, mode] = out["strict"]
            row, g = ((d["arm"][pause] == a) & ((fault == 1) | (mode == 0))[:, None]).nonzero(as_tuple=True)
            i = pause[row]
            for k in y:
                y[k][i, mode, g] = out[k][row, d["choice"][i, g]]
        if not legacy:
            proof[pause, a] = trials[a, 2]["strict"]

    # 剩下的场景只执行已选动作。同一开场和实际条件下仅合并完全相同的指令。
    if not legacy:
        arm, route = d["arm"], d["choice"]
        for mode in (0, 1):
            use = (scene != 4) | ((f != 1) & (mode == 1))
            rows = torch.where(use)[0]
            r, b = (ratio, angle) if mode else (torch.ones(N), torch.zeros(N))
            first = d["action"][rows[:, None], arm[rows]]
            cmd = d["pool"][rows[:, None], arm[rows], route[rows]]
            key = torch.cat([rows[:, None, None].expand_as(cmd[:, :, :1]), first, cmd], 2)
            unique, inv = torch.unique(key.flatten(0, 1), dim=0, return_inverse=True)
            i = unique[:, 0].long()
            out = prev.execute(team, controllers, tuple(t[i] for t in op), wall[i], truth[i],
                               unique[:, 1:3], unique[:, None, 3:], r[i % N], b[i % N], gpu)
            for k in y:
                y[k][rows, mode] = out[k][inv, 0].view(len(rows), -1)
    return dict(**d, scene=scene, truth=truth, fault=f, outcomes=outcomes, proof=proof, **y)


def summary(d, pause):
    rows = []
    for g in range(len(POLICIES)):
        def count(mask, mode, top=False):
            ok = d["strict"][mask, mode, g]
            ranks = []
            if pause and top:
                wins = d["outcomes"][mask, :, mode]
                selected = wins[torch.arange(len(ok)), d["arm"][mask, g]]
                ranks = take(selected, d["order"][mask, g, :3]).sum(0).tolist()
                if g < 2:
                    ranks[1:] = [None, None]
                assert ranks[0] == int(ok.sum())
            return dict(n=len(ok), strict=int(ok.sum()), hits=int(d["hit"][mask, mode, g].sum()),
                        paused=int((d["kind"][mask, mode, g] == 4).sum()), top=ranks)
        old, new = d["strict"][:, 0, 0], d["strict"][:, 0, g]
        rows.append(dict(clean=count(slice(None), 0, True),
                         byFault=[count(d["fault"] == k, 1, k == 1) for k in (1, 2, 3)],
                         loss45=int((old & ~new).sum()), gain45=int((~old & new).sum())))
    keys = list(d) if pause else ["choice", "arm", "strict", "kind", "hit", "truth", "fault", "action"]
    if int(d["scene"][0]) == 5:
        keys += ["horizontal", "contact"]
    return dict(rows=rows, n=len(d["scene"]), world=int(d["scene"][0]), audit={k: d[k].tolist() for k in keys})


def matched(d, mask):
    # 事后固定同批换位总数。随机对照对每局及其八位挑战者等概率，直接求期望。
    rows = torch.where(mask)[0]
    base = d["order"][rows, 8]
    won = take(d["outcomes"][rows, d["arm"][rows, 8], 1], base)
    swaps = int((base[:, 0] != d["choice"][rows, 10]).sum())
    gain, alt = d["plainNet"][rows].max(1)
    ix = gain.argsort(descending=True, stable=True)[:swaps]
    plain = won[:, 0].clone()
    plain[ix] = won[ix, 1+alt[ix]]
    diff = won[:, 1:].double().mean(1)-won[:, 0].double()
    return dict(swaps=swaps, base=int(won[:, 0].sum()), hard=int(d["strict"][rows, 1, 10].sum()),
                plain=int(plain.sum()), random=float(won[:, 0].sum()+swaps*diff.mean()))


def diagnostic(d, twin):
    cap = d["fault"] == 1
    idx = torch.arange(len(cap))
    anchor = idx, 0, d["anchor"]
    normal, limited = d["outcomes"].unbind(2)
    bad = normal[anchor] & ~d["proof"][anchor]
    split = (d["horizontal"]-twin["horizontal"]).abs().amax(2) > .001
    routes, repairs = [], []

    def count(v):
        return int((v & cap).sum())

    for g in range(len(POLICIES)):
        order, a = d["order"][:, g], d["arm"][:, g]
        ids = order[:, :1] if g < 2 else order
        ranked = take(limited[idx, a], ids)
        won = ranked[:, 0]
        previous = d["choice"][:, 8] if g >= 9 else ids[:, 0]
        if g == 2:
            previous = d["previousTop"]
        old = limited[idx, a, previous]
        assert torch.equal(won[cap], d["strict"][cap, 1, g])
        joint = take((normal & limited & d["proof"])[idx, a], ids)
        repairs.append(dict(refuted=int(bad.sum()), possible=int((bad & joint.any(1)).sum()),
                            reliable=int((bad & joint[:, 0]).sum())))
        second = ~won & ranked[:, 1:2].any(1)
        covered = ranked.any(1)
        routes.append(dict(active=int(a.sum()), located=int(d["location"][idx, a].sum()),
                           split=int(split[idx, a].sum()), coverage=count(covered), picked=count(won),
                           second=count(second), deep=count(covered & ~won & ~second),
                           changed=count((ids[:, 0] != 0) | (d["action"][idx, a] != d["action"][:, 0]).any(1)),
                           saved=count(~limited[:, 0, 0] & won), spoiled=count(limited[:, 0, 0] & ~won),
                           swaps=count(previous != ids[:, 0]), rankWins=count(won & ~old),
                           rankLoss=count(~won & old)))
    return dict(routes=routes, matched=matched(d, cap), pairN=len(cap), n=int(cap.sum())), repairs


def report(seeds, get):
    blocks = join([get(i, s) for i, s in enumerate(seeds)])
    groups = [{k: v[blocks["scene"] == w] for k, v in blocks.items()} for w in range(6)]
    for field in ("action", "arm", "fault"):
        assert all(torch.equal(g[field], groups[0][field]) for g in groups)
    diag, repairs = diagnostic(groups[4], groups[5])
    return dict(seeds=seeds, stats=[summary(g, i == 4) for i, g in enumerate(groups[:5])],
                twin=summary(groups[5], False), diagnosis=diag, repair=repairs)

def benchmark(model, previous, seed, d, gpu):
    op, wall = inputs(seed, False)
    pos, vel, target = world.first.opening(op)[2:5]
    rows = torch.arange(len(pos))
    views = {}
    for g in (3, 4, 8):
        arm = d["arm"][:, g]
        views[g] = world.opening(op, wall, d["action"][rows, arm])
    repeats, details = [], []
    for rep in range(3):
        times, parts = [0.]*11, [None]*11
        for j in range(8):
            g = 3+(j+rep*3) % 8
            ref = 8 if g >= 8 else 3 if g in (3, 7) else 4
            # 画面与两套备选已备好。计时只取本组决定使用的那一套。
            start = perf_counter()
            if ref == 3:
                arm = torch.zeros_like(rows)
                near = torch.where(pos[:, 1] < 16, 10.25, 21.75)
                edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
                action = lab.limit(edge/(edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)-vel)
            else:
                proposal, _, obs = data.propose(pos, vel, target)
                arm = value.gate(model, obs)[0] if ref == 8 else torch.ones_like(rows)
                action = proposal[rows, arm]
            first = perf_counter()
            x = world.factors(views[ref], d["pool"][rows, arm], gpu)
            physics = perf_counter()
            _, v = value.values(model, previous, x, arm, g)
            order = value.rank(v, x)
            rank = perf_counter()
            order = value.duel(model, previous, x, order, g)[0]
            end = perf_counter()
            times[g] = end-start
            parts[g] = [first-start, physics-first, rank-physics, end-rank]
            assert torch.equal(arm, d["arm"][:, g]) and torch.equal(action, d["action"][rows, arm])
            assert torch.equal(order, d["order"][:, g])
        repeats.append(times)
        details.append(parts)
    return dict(seed=seed, n=len(pos), repeats=repeats, parts=details, seconds=[sorted(v)[1] for v in zip(*repeats)])


def timing(model, clocks, a, b):
    assert [x["seed"] for x in clocks] == list(TEST+CHECK)
    def cost(batches, times, i=3, j=10):
        base, end = (sum(t["seconds"][g] for t in times) for g in (i, j))
        net = sum(r[j]["picked"]-r[i]["picked"] for r in (x["diagnosis"]["routes"] for x in batches))
        return dict(base=base, final=end, seconds=end-base, net=net, perSecond=net/(end-base) if end > base else None)

    rates = [cost([a], clocks[:3]), cost([b], clocks[3:]), cost([a, b], clocks)]
    groups = [None]*3
    for g in range(3, 11):
        d = cost([a, b], clocks, 3, g)
        groups.append(dict(group=g, seconds=d["final"], delta=d["seconds"], net=d["net"], perSecond=d["perSecond"]))
    edges = ((3, 4), (4, 5), (5, 6), (7, 8), (6, 8), (8, 9), (9, 10), (8, 10))
    return dict(groups=groups, batches=clocks, train=model["trainSeconds"], rates=rates, **rates[-1],
                increments=[dict(source=i, target=j, **cost([a, b], clocks, i, j)) for i, j in edges],
                n=sum(c["n"] for c in clocks))


def replay(model, past, gpu):
    # 原77次漏选只在原主动首推的九条中复核，历史结果不参与训练。
    cases = []
    for batch in (past, past["confirm"]):
        a = batch["stats"][4]["audit"]
        for i, seed in enumerate(batch["seeds"]):
            sl = slice(i*N, (i+1)*N)
            op, wall = inputs(seed, True)
            scene = world.opening(op, wall, torch.tensor(a["action"][sl])[:, 1])
            x = world.factors(scene, torch.tensor(a["pool"][sl])[:, 1], gpu)
            order = value.rank(value.calibrated(model, x, torch.ones(N, dtype=torch.long))[1], x)
            new = value.duel(model, None, x, order, 10)[0][:, 0]
            selected = torch.tensor(a["fault"][sl]) == 1
            before = torch.tensor(a["order"][sl])[:, 9]
            y = torch.tensor(a["outcomes"][sl])[:, 1, 1]
            cases.append(dict(seed=torch.full_like(new[selected], seed), row=torch.where(selected)[0],
                              ranked=take(y, before)[selected], new=new[selected],
                              won=y[torch.arange(N), new][selected]))
    d = join(cases)
    old, new = d["ranked"][:, 0], d["won"]
    missed = ~old & d["ranked"].any(1)
    assert int(missed.sum()) == 77 and int(old.sum()) == 59
    return dict(old=int(old.sum()), missed=int(missed.sum()), recovered=int((missed & new).sum()),
                spoiled=int((old & ~new).sum()), won=int(new.sum()), audit={k: v.tolist() for k, v in d.items()})


def package(model, device, history, clocks, get):
    old = summary(join([get(i, s) for i, s in enumerate(OLD)]), True)
    past = json.loads(prev.REPORT.read_text("utf8"))
    for k in ("strict", "kind", "hit"):
        real = torch.tensor(old["audit"][k])[:, 0, :3]
        expected = torch.tensor(past["legacy"]["audit"][k])[:, 0, [0, 1, 9]]
        assert torch.equal(real, expected)
    a, b = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=past["worlds"], faults=past["faults"], device=device,
                trainSeeds=model["trainSeeds"], oldSeeds=OLD, training=model["training"], n=N,
                threshold=model["threshold"], cost=value.COST, weights=value.WEIGHTS,
                margins=[model[k]["margin"] for k in ("plain", "hard")], timing=timing(model, clocks, a, b),
                legacy=old, history=history, **a, confirm=b)

def train(samples):
    model = value.fit(samples)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


@torch.no_grad()
def evaluate():
    teams, controllers, refs = prev.teams(), frozen(), prev.references()
    previous = prev.load_model()
    clocks, samples = [], {}
    with closing(GPU()) as gpu:
        for lesson in range(61, 73):
            seeds, a = data.history(lesson)
            samples[seeds[0]] = data.paired(seeds[0], 0, a, teams[0], controllers, gpu)
        model = train(samples)
        history = replay(model, json.loads(prev.REPORT.read_text("utf8")), gpu)

        def run(i, s):
            d = stage.prepare(teams[i], controllers, gpu, refs, s)
            choice = plan(model, previous, d)
            if s not in OLD:
                clocks.append(benchmark(model, previous, s, choice, gpu))
            trials = stage.trials(teams[i], controllers, gpu, s, d)
            return exam(teams[i], controllers, s, choice, trials, gpu)

        return package(model, gpu.device, history, clocks, run)


CASES = (
    ("保住定位 · 33", 33, [8, 7]),
    ("值得探测 · 3", 3, [7, 23]),
    ("探测失手 · 29", 29, [22, 19]),
    ("混合经验 · 71", 71, [9, 15]),
    ("挑战救回 · 64", 64, [8, 21]),
    ("挑战改坏 · 55", 55, [24, 7]),
    ("先错后救 · 183", 183, [9, 23]),
    ("普通挑战失手 · 28", 28, [9, 21]),
)


def publish(result, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson75 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**result, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
