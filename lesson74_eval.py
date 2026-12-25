"""第74课。首推、评分与挑战分开比较，裁判与模型严格隔离。"""
from contextlib import closing
import json
from time import perf_counter

import torch

import lesson73_eval as prior
import lesson74_value as value
import lesson74_world as world
from experiment import RUNS
from lesson39_eval import teams
from lesson43_plan import GPU
from lesson44_eval import join
from lesson50_world import disturbance
from lesson54_world import N, OLD, inputs, frozen, lab
from lesson74_value import ARMS, POLICIES, WIDTHS, take

TEST = (74101, 74102, 74103)
CHECK = (74201, 74202, 74203)
NETWORK = RUNS/"lesson74_value.json"
REPORT = RUNS/"lesson74.json"


def load_model():
    return json.loads(NETWORK.read_text("utf8"))


def plan(model, models, controllers, op, wall, baseline, gpu):
    root = world.first.opening(op)
    action, probe = world.design(*root[2:5])
    fixed = lab.opening(op, wall)
    assert torch.equal(action[:, 0], fixed[5][0]["action"])
    active = world.opening(op, wall, action[:, 1])
    pools = [baseline["pool"], world.generate(models, controllers, active, gpu)]
    scenes = [fixed, active]
    features = [world.factors(scene, pool, gpu) for scene, pool in zip(scenes, pools)]
    valid = baseline["valid"]
    results = [value.assess(model, x, valid if i == 0 else None) for i, x in enumerate(features)]
    old = baseline["order"][:, [0, 1, 9, 7]]
    assert torch.equal(old[:, :, 0], baseline["choice"][:, [0, 1, 9, 7]])
    orders = list(old.unbind(1))
    orders.append(results[0]["orders"][1])
    orders.extend(results[ARMS[i]]["orders"][WIDTHS[i]] for i in range(5, len(ARMS)))
    order = torch.stack(orders, 1)
    allowed = torch.full_like(order[:, :, 0], 9)
    allowed[:, :2] = 1
    allowed[:, 2] = torch.where(baseline["expanded"][:, 9], valid, 4)
    allowed[:, 3:5] = valid[:, None]
    visible = [world.observe(s) for s in scenes]
    data = {k: torch.stack([r[k] for r in results], 1)
            for k in ("values", "raw", "before", "probability", "net")}
    data.update({k: torch.stack([r[k] for r in visible], 1) for k in visible[0]})
    data.update(action=action, probe=probe, pool=torch.stack(pools, 1), order=order,
                choice=order[:, :, 0], allowed=allowed, oldScores=baseline["scores"][:, [0, 1, 9, 7]],
                menu=baseline["menu"], test=baseline["test"], anchor=baseline["anchor"])
    return data, scenes


def play(models, controllers, op, wall, action, cmd, r, a, gpu):
    opened = world.opening(op, wall, action)
    log = world.env.prev.base.play(models, controllers, op, wall, opened, cmd, r, a, gpu)
    assert torch.equal(log["steps"][0]["action"], action)
    assert len(log["steps"]) == 3 and log["path"].size(1) == 80
    return log


def execute(models, controllers, op, wall, truth, action, commands, ratio, angle, gpu):
    # 只合并同场且执行结果相同的失效推力。真实路径始终从相应首推开始。
    n, k = commands.shape[:2]
    i, j = ((ratio[:, None] != 0) | (torch.arange(k) == 0)).nonzero(as_tuple=True)
    blocks = []
    for ix in torch.arange(len(i)).split(384):
        u = i[ix]
        start = tuple(x[u] for x in op)
        log = play(models, controllers, start, wall[u], action[u], commands[u, j[ix]], ratio[u], angle[u], gpu)
        y = lab.evaluate_route(start, wall[u], log, truth[u])
        blocks.append({key: y[key] for key in ("strict", "hit", "kind")})
    lookup = torch.zeros(n, k, dtype=torch.long)
    lookup[i, j] = 1
    lookup = lookup.flatten().cumsum(0).view(n, k)-1
    return {key: z[lookup] for key, z in join(blocks).items()}


def exam(models, controllers, s, data, gpu, original=None):
    legacy = s in OLD
    op, wall = inputs(s, legacy)
    n = len(wall)
    scene = torch.full((n,), 4) if legacy else torch.arange(n)//N
    truth = torch.where(scene == 5, torch.where(wall[:, 3] > 0, 2, 1), scene)
    fault, ratio, angle = disturbance(N, s, 0 if legacy else None)
    f = fault.repeat(n//N)
    pause = torch.where(scene == 4)[0]
    choice = data["choice"]
    y = {k: torch.zeros(n, 2, len(ARMS), dtype=dtype) for k, dtype in
         (("strict", torch.bool), ("hit", torch.bool), ("kind", torch.long))}
    scores = torch.zeros(n, 2, 2, 9, dtype=torch.bool)
    proof = torch.zeros(n, 2, 9, dtype=torch.bool)
    for arm in (0, 1):
        groups = torch.where(torch.tensor(ARMS) == arm)[0]
        pool, action = data["pool"][:, arm], data["action"][:, arm]

        def run(i, cmd, r, a):
            return execute(models, controllers, tuple(x[i] for x in op), wall[i], truth[i], action[i], cmd, r, a, gpu)

        # 全量正常与限幅只用于停顿题的排名审计，故障2、3只执行实际选中的路线。
        for mode in ([0] if legacy else [0, 1]):
            _, r, a = disturbance(N, s, mode)
            if arm == 0 and original is not None:
                tail = run(pause, pool[pause, 8:], r, a)
                results = {k: torch.cat([original[k][:, mode], v], 1) for k, v in tail.items()}
            else:
                results = run(pause, pool[pause], r, a)
            scores[pause, arm, mode] = results["strict"]
            rows = torch.where(fault == mode)[0] if mode else torch.arange(N)
            for name in y:
                y[name][pause[rows, None], mode, groups] = results[name][rows[:, None], choice[pause[rows, None], groups]]
        if legacy:
            continue
        r, a = data["test"][pause].unbind(1)
        proof[pause, arm] = run(pause, pool[pause], r, a)["strict"]
        selected = torch.zeros(n, 9, dtype=torch.bool).scatter_(1, choice[:, groups], True)
        for mode in (0, 1):
            use = (scene != 4) | ((f != 1) & (mode == 1))
            i, j = (selected & use[:, None]).nonzero(as_tuple=True)
            r, a = (ratio, angle) if mode else (torch.ones(N), torch.zeros(N))
            z = run(i, pool[i, j, None], r[i % N], a[i % N])
            rows = torch.where(use)[0][:, None]
            for name in y:
                table = y[name].new_zeros(n, 9)
                table[i, j] = z[name][:, 0]
                y[name][rows, mode, groups] = table[rows, choice[rows, groups]]
    return dict(**data, scene=scene, truth=truth, fault=f, outcomes=scores, proof=proof, **y)


def summary(d, pause):
    n = len(d["fault"])
    rows = []
    for i, arm in enumerate(ARMS):
        order = d["order"][:, i]
        def count(mask, branch, top=False):
            won = d["strict"][mask, branch, i]
            ranks = []
            if pause and top:
                if i < 2:
                    ranks = [int(won.sum()), None, None]
                else:
                    ranks = take(d["outcomes"][mask, arm, branch], order[mask, :3]).sum(0).tolist()
                assert ranks[0] == int(won.sum())
            return dict(n=len(won), strict=int(won.sum()), hits=int(d["hit"][mask, branch, i].sum()),
                        paused=int((d["kind"][mask, branch, i] == 4).sum()), top=ranks)

        clean = count(slice(None), 0, True)
        by_fault = [count(d["fault"] == f, 1, f == 1) for f in (1, 2, 3)]
        old = d["strict"][:, 0, 0]
        new = d["strict"][:, 0, i]
        rows.append(dict(clean=clean, byFault=by_fault, loss45=int((old & ~new).sum()),
                         gain45=int((~old & new).sum())))
    keys = list(d) if pause else ["choice", "strict", "kind", "hit", "fault", "truth", "action"]
    if int(d["scene"][0]) == 5:
        keys += ["horizontal", "contact"]
    return dict(rows=rows, n=n, world=int(d["scene"][0]), audit={k: d[k].tolist() for k in keys})


def diagnostic(d, twin):
    cap = d["fault"] == 1
    n = len(cap)
    normal, limited = d["outcomes"].unbind(2)
    old = limited[:, 0, 0]
    anchor = torch.arange(n), 0, d["anchor"]
    bad = normal[anchor] & ~d["proof"][anchor]
    rows = torch.arange(n)
    repair, routes = [], []

    def count(flag):
        return int((flag & cap).sum())

    for i, arm in enumerate(ARMS):
        idx = d["choice"][:, i]
        ordered_ids = d["order"][:, i]
        ranked = take(limited[:, arm], ordered_ids)
        mask = torch.arange(9) < d["allowed"][:, i:i+1]
        covered = (ranked & mask).any(1)
        won = ranked[:, 0]
        assert torch.equal(won[cap], d["strict"][cap, 1, i])
        assert torch.equal(normal[rows, arm, idx], d["strict"][:, 0, i])
        previous = d["before"][:, arm, 0] if WIDTHS[i] else idx
        prior_won = limited[rows, arm, previous]
        triple = normal[:, arm] & limited[:, arm] & d["proof"][:, arm]
        usable = (take(triple, ordered_ids) & mask).any(1)
        reliable = bad & triple[rows, idx]
        repair.append(dict(refuted=int(bad.sum()), possible=int((bad & usable).sum()), reliable=int(reliable.sum())))
        second = ~won & mask[:, 1] & ranked[:, 1]
        routes.append(dict(picked=count(won), coverage=count(covered), second=count(second),
                           deep=count(covered & ~won & ~second), changed=count((idx != 0) | ((d["action"][:, arm] != d["action"][:, 0]).any(1))),
                           saved=count(~old & won), spoiled=count(old & ~won), swaps=count(idx != previous),
                           rankWins=count(won & ~prior_won), rankLoss=count(~won & prior_won)))
    assert torch.equal(d["action"], twin["action"])
    different = (d["horizontal"]-twin["horizontal"]).abs().amax(2) > .001
    when = (d["contact"] != twin["contact"])
    diag = dict(n=int(cap.sum()), pairN=n, routes=routes, fixedSplit=int(different[:, 0].sum()),
                activeSplit=int(different[:, 1].sum()), changedFirst=int((d["action"][:, 0] != d["action"][:, 1]).any(1).sum()),
                predicted=d["probe"][:, :, 0].mean(0).tolist(), located=d["location"].sum(0).tolist(),
                contactSplit=when.sum(0).tolist(), newSplit=int((~different[:, 0] & different[:, 1]).sum()),
                lostSplit=int((different[:, 0] & ~different[:, 1]).sum()))
    return diag, repair


def report(seeds, get):
    data = join([get(i, s) for i, s in enumerate(seeds)])
    groups = [{k: v[data["scene"] == w] for k, v in data.items()} for w in range(6)]
    diag, repair = diagnostic(groups[4], groups[5])
    assert all(torch.equal(g["action"], groups[0]["action"]) for g in groups)
    assert all(torch.equal(g["fault"], groups[0]["fault"]) for g in groups)
    return dict(seeds=seeds, stats=[summary(g, i == 4) for i, g in enumerate(groups[:5])],
                twin=summary(groups[5], False), diagnosis=diag, repair=repair)


def replay(model, previous, gpu):
    blocks = []
    for b in (previous, previous["confirm"]):
        a = b["stats"][4]["audit"]
        for i, s in enumerate(b["seeds"]):
            part = slice(i*N, (i+1)*N)
            pool = torch.tensor(a["pool"][part])
            scene = lab.opening(*inputs(s, True))
            x = world.factors(scene, pool, gpu)
            valid = torch.tensor(a["valid"][part])
            results = value.assess(model, x, valid)
            actual = torch.tensor(a["four_strict"][part])[:, 1]
            order = torch.tensor(a["order"][part])
            original = order[:, 9]
            width = torch.where(torch.tensor(a["expanded"][part])[:, 9], valid, 4)
            winners = take(actual, original) & (torch.arange(9) < width[:, None])
            # 原名单完全冻结，单查评分，另报全部九条和挑战。新首推会改变物理路径，不沿用旧标签。
            mask = torch.zeros_like(actual).scatter_(1, original, torch.arange(9) < width[:, None])
            restricted = value.rank(results["raw"].masked_fill(~mask, -1.), x)
            choices = torch.stack([order[:, 0, 0], order[:, 1, 0], original[:, 0], order[:, 7, 0],
                                   results["orders"][1][:, 0], results["before"][:, 0],
                                   results["orders"][9][:, 0], restricted[:, 0]], 1)
            selected = torch.tensor(a["fault"][part]) == 1
            blocks.append(dict(winners=winners[selected], picked=take(actual, choices)[selected],
                               seed=torch.full_like(width, s)[selected], row=torch.arange(N)[selected],
                               choice=choices[selected]))
    d = join(blocks)
    before = d["winners"][:, 0]
    missed = ~before & d["winners"].any(1)
    assert int(missed.sum()) == 83 and int(before.sum()) == 67
    def counts(flag):
        saved = flag.sum(0).tolist()
        return saved[:6]+[None]*4+saved[6:7]
    return dict(missed=int(missed.sum()), old=int(before.sum()), recovered=counts(missed[:, None] & d["picked"]),
                spoiled=counts(before[:, None] & ~d["picked"]), won=counts(d["picked"]),
                sameMenu=dict(recovered=int((missed & d["picked"][:, -1]).sum()),
                              spoiled=int((before & ~d["picked"][:, -1]).sum())),
                audit={k: v.tolist() for k, v in d.items()})


def benchmark(model, seed, data, gpu):
    """物理复核与决策计时。现场、图像、候选已备好，重新计算首推并核对路线。"""
    op, wall = inputs(seed, False)
    root = world.first.opening(op)
    pos, vel, target = root[2:5]
    scenes = [world.opening(op, wall, data["action"][:, i]) for i in range(2)]
    repeats, details = [], []
    for rep in range(3):
        times, parts = [0.]*11, [None]*11
        for j in range(7):
            group = 4+(j+rep*3) % 7
            arm, width = ARMS[group], WIDTHS[group]
            begin = perf_counter()
            if arm:
                a = world.design(pos, vel, target)[0][:, 1]
            else:
                near = torch.where(pos[:, 1] < 16, 10.25, 21.75)
                edge = torch.stack([16-pos[:, 0], near-pos[:, 1]], 1)
                a = lab.limit(edge/(edge.norm(dim=1, keepdim=True)/1.4).clamp(5., 10.)-vel)
            after_first = perf_counter()
            x = world.factors(scenes[arm], data["pool"][:, arm], gpu)
            after_physics = perf_counter()
            _, raw = value.score(model, x)
            if group == 4:
                raw.masked_fill_(torch.arange(9) >= data["allowed"][:, group:group+1], -1.)
            order = value.rank(raw, x)
            if width:
                _, net = value.compare(model, x, order[:, :width])
                order = value.challenge(order, net, model["margin"])
            end = perf_counter()
            parts[group] = [after_first-begin, after_physics-after_first, end-after_physics]
            times[group] = end-begin
            assert torch.equal(a, data["action"][:, arm])
            assert torch.equal(order, data["order"][:, group])
        repeats.append(times)
        details.append(parts)
    return dict(seed=seed, n=len(pos), repeats=repeats, parts=details, seconds=[sorted(v)[1] for v in zip(*repeats)])


def timing(model, clocks, first, second):
    assert [c["seed"] for c in clocks] == list(TEST+CHECK)

    def comparison(batches, measures, group, base=5):
        before = sum(c["seconds"][base] for c in measures)
        after = sum(c["seconds"][group] for c in measures)
        seconds = after-before
        net = sum(b["diagnosis"]["routes"][group]["picked"]-b["diagnosis"]["routes"][base]["picked"]
                  for b in batches)
        return dict(base=before, final=after, seconds=seconds, net=net,
                    perSecond=net/seconds if seconds > 0 else None)

    rates = [comparison(b, t, 9) for b, t in (([first], clocks[:3]), ([second], clocks[3:]),
                                               ([first, second], clocks))]
    groups = [None]*4
    for i in range(4, 11):
        v = comparison([first, second], clocks, i)
        groups.append(dict(group=i, seconds=v["final"], delta=v["seconds"], net=v["net"], perSecond=v["perSecond"]))
    increments = [dict(source=a, target=b, **comparison([first, second], clocks, b, a))
                  for a, b in ((4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (6, 9), (10, 9))]
    return dict(increments=increments, n=sum(c["n"] for c in clocks), train=model["trainSeconds"], groups=groups,
                batches=clocks, rates=rates, **rates[-1])



def references():
    last, old = prior.last, prior.previous70
    model59, (base, former, refs) = last.references()
    model60 = json.loads(last.NETWORK.read_text("utf8"))
    earlier = ((old.archive.load_model(), old.thresholds.load_model()), old.safety.load_model())
    chain = prior.previous69.load_model(), (old.correction.load_model(), old.earlier_eval.load_model(), earlier)
    return (model59, base, former, refs, model60, chain, old.load_model(),
            prior.previous71.load_model(), prior.prior.load_model(), prior.load_model())


def baseline(team, controllers, op, wall, gpu, bundle, seed, index):
    model59, base, former, refs, model60, chain, m70, m71, m72, m73 = bundle
    last, old = prior.last, prior.previous70
    original = world.env.prev.forecasts(team, controllers, op, wall, gpu, expand=world.env.expand)
    visible = prior.combine(original, prior.extra(team, controllers, op, wall, gpu))
    ref = last.v58.decide(base, former, visible, prior.prepare(refs, op, wall, visible, gpu))
    ref = last.decide(model60, visible, last.last.decide(model59, visible, ref, seed, 2+int(index == 2)))
    opened = lab.opening(op, wall)
    parent = old.value.decide(m70, chain, visible, ref, opened, gpu)
    earlier = prior.previous71.value.review(m71, m70, visible, parent, opened, gpu)
    ranked = prior.prior.value.review(m72, visible, earlier, opened, gpu)
    return prior.value.review(m73, m72, visible, ranked, opened, gpu)


def train(gpu):
    samples = {}
    for lesson in range(61, 73):
        record = json.loads((RUNS/f"lesson{lesson}.json").read_text("utf8"))
        for batch in (record, record["confirm"]):
            a = batch["stats"][4]["audit"]
            for i, s in enumerate(batch["seeds"]):
                rows = slice(i*N, (i+1)*N)
                opened = lab.opening(*inputs(s, True))
                x = world.factors(opened, torch.tensor(a["pool"][rows]), gpu)
                normal, cap = torch.tensor(a["four_strict"][rows])[:, :2].unbind(1)
                triple = normal & cap & torch.tensor(a["proof"][rows])
                samples[s] = dict(x=x, y=torch.stack([cap, normal, triple], 2).float())
    model = value.fit(samples)
    model["trainSeeds"] = sorted(samples)
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def package(model, device, history, clocks, get):
    old = summary(join([get(i, s) for i, s in enumerate(OLD)]), True)
    prev = json.loads(prior.REPORT.read_text("utf8"))
    for k in ("hit", "kind", "strict"):
        actual = torch.tensor(old["audit"][k])[:, 0, :4]
        expected = torch.tensor(prev["legacy"]["audit"][k])[:, 0, [0, 1, 9, 7]]
        assert torch.equal(actual, expected)
    a, b = report(TEST, get), report(CHECK, get)
    return dict(policies=POLICIES, worlds=prev["worlds"], faults=prev["faults"], device=device,
                trainSeeds=model["trainSeeds"], oldSeeds=OLD, training=model["training"], n=N,
                margin=model["margin"], calibration=model["calibration"], weights=value.WEIGHTS,
                arms=ARMS, widths=WIDTHS, timing=timing(model, clocks, a, b),
                legacy=old, history=history, **a, confirm=b)


@torch.no_grad()
def evaluate():
    models, controllers, bundle = teams(), frozen(), references()
    clocks = []
    with closing(GPU()) as gpu:
        model = train(gpu)
        history = replay(model, json.loads(prior.REPORT.read_text("utf8")), gpu)

        def run(i, s):
            op, wall = inputs(s, s in OLD)
            old = baseline(models[i], controllers, op, wall, gpu, bundle, s, i)
            data, _ = plan(model, models[i], controllers, op, wall, old, gpu)
            if s not in OLD:
                clocks.append(benchmark(model, s, data, gpu))
            return exam(models[i], controllers, s, data, gpu)

        return package(model, gpu.device, history, clocks, run)

CASES = (
    ("快慢板实验 · 10", 10, [6, 18]),
    ("动作编号 · 17", 17, [9, 11]),
    ("同池换评分 · 4", 4, [9, 22]),
    ("证据与胜负 · 11", 11, [8, 7]),
    ("挑战榜首 · 554", 554, [8, 11]),
    ("后排的挑战 · 1355", 1355, [26, 13]),
    ("名单末端 · 2", 2, [23, 14]),
    ("首推的代价 · 7", 7, [7, 9]),
)

def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=g, fault=1) for name, s, g in CASES]
    if demo is None:
        from lesson74 import interactive
        _, s, goal = CASES[0]
        demo = interactive(s, 4, goal, 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
