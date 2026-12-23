"""按开场种子隔离训练、校准、主测和复测。三条分支走同样的末推控制器。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS, exam
from lesson43_plan import GPU
from lesson44_eval import N, bundle, join
from lesson44_value import load as load_last
from lesson45 import POLICIES, REPORT, branch, outcomes, prepare, run_experiment
from lesson45_report import summary
from lesson45_value import calibrate, decide, fit, load, save

TRAIN = tuple(range(45031, 45037))
CAL = (45011, 45012, 45013)
TEST = (45101, 45102, 45103)
CHECK = (45201, 45202, 45203)
OLD = (44101, 44102, 44103)


@torch.no_grad()
def collect(seed, models, net, gpu, choose=None, legacy=False):
    if legacy:
        op, walls = exam(N, seed, 4)
        order = torch.arange(N)
    else:
        op, walls, order = bundle(N, seed)
    inputs, results, choices = [], [], [[] for _ in range(len(POLICIES)+1)]
    for ix in order.split(N):
        start = tuple(z[ix % N] for z in op)
        wall = walls[ix]
        x, steps, scene = prepare(models, start, wall, gpu)
        if choose is not None:
            for group, d in zip(choices, choose(x), strict=True):
                group.append(d)
        truth = torch.full_like(ix, 4) if legacy else torch.where(
            ix//N == 5, torch.where(wall[:, 3] > 0, 2, 1), ix//N)
        y = outcomes([branch(models, net, start, wall, scene, s, gpu, truth)[0] for s in steps])
        inputs.append(x)
        results.append(y)
    undo = order.argsort()
    y = join(results, undo)
    print(seed, "通过", y["strict"].sum(0).tolist(), "有路", y["available"].sum(0).tolist(),
          "进球", y["hit"].sum(0).tolist(), flush=True)
    return join(inputs, undo), y, [join(g, undo) for g in choices if g]


def combine(data):
    pairs, outcomes_, choices = zip(*data, strict=True)
    return join(pairs), join(outcomes_), [join(parts) for parts in zip(*choices, strict=True)]


def assess(world, y, decisions):
    g = summary(world, y, decisions[:4])
    # 第五个对照仅把末组的风险头换回普通训练，使用相同的风险决策公式。
    g["unweighted"] = summary(world, y, decisions[:3]+[decisions[4]])["rows"][3]
    g["audit"]["ordinaryChoice"] = decisions[4]["choice"].tolist()
    ids = torch.arange(g["n"])
    c = decisions[3]["choice"]
    g["ceiling"] = int(y["strict"].any(1).sum())
    g["canPrepare"] = int(y["available"].any(1).sum())
    g["oneRoute"] = [dict(strict=int(y["strict"][:, i].sum()), hit=int(y["hit"][:, i].sum()))
                     for i in range(3)]
    if world == 4:
        past = y["strict"][:, 0]
        any_last = y["available"][:, 0]
        g["recovery"] = {}
        for key, take in (("noOption", ~any_last), ("missed", any_last & ~past), ("passed", past)):
            g["recovery"][key] = dict(n=int(take.sum()), changed=int(((c != 0) & take).sum()),
                                      available=int((y["available"][ids, c] & take).sum()),
                                      strict=int((y["strict"][ids, c] & take).sum()),
                                      possible=int((y["strict"].any(1) & take).sum()))
    return g


def report(seeds, x, y, choices):
    group = torch.arange(len(y["hit"]))//N % 6
    groups = []
    for w in range(6):
        def select(d):
            return {k: v[group == w] for k, v in d.items()}
        groups.append(assess(w, select(y), [select(d) for d in choices]))
    same = torch.stack([(v[group == 4] == v[group == 5]).flatten(1).all(1) for v in x.values()]).all(0)
    for d in choices:
        assert torch.equal(d["choice"][group == 4][same], d["choice"][group == 5][same])
    totals = []
    for rows in zip(*[g["rows"]+[g["unweighted"]] for g in groups], strict=True):
        totals.append(dict(hits=sum(r["hits"] for r in rows), worst=min(r["hits"] for r in rows),
                           strict=rows[4]["strictJoint"], available=rows[4]["available"],
                           severe=rows[4]["severe"], falsePause=rows[5]["paused"],
                           meanRegret=sum(r["meanRegret"] for r in rows)/6,
                           riskBrier=sum(r["riskBrier"] for r in rows)/6))
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], same16=int(same.sum()), totals=totals)


def legacy(y, decisions):
    g = assess(4, y, decisions)
    old = json.loads(REPORT.with_name("lesson44.json").read_text("utf8"))
    a = old["stats"][4]["audit"]
    assert list(OLD) == old["seeds"]
    assert g["n"] == len(a["strict"])
    for k in ("kind", "strict", "hit"):
        assert y[k][:, 0].tolist() == [row[c] for row, c in zip(a[k], a["decisions"][-1]["choice"], strict=True)]
    assert y["available"][:, 0].tolist() == list(map(any, a["strict"]))
    return g


def evaluate():
    with closing(GPU()) as gpu:
        models, terminal = teams(), load_last()
        def run(seeds, choose=None, old=False):
            return combine([collect(s, models[i % len(models)], terminal, gpu, choose, old)
                            for i, s in enumerate(seeds)])
        x, y, _ = run(TRAIN)
        net = fit(x, y)
        z, t, _ = run(CAL)
        grid = calibrate(net, z, t, N)
        save(net)
        net = load()
        def choose(x):
            return decide(net, x)
        past = legacy(*run(OLD, choose, True)[1:])
        main = report(TEST, *run(TEST, choose))
        check = report(CHECK, *run(CHECK, choose))
        return package(net, grid, gpu.device, main, check, past)


def package(net, grid, device, main, check, past):
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                price=float(net.price), margin=round(float(net.margin), 3), grid=grid, device=device,
                oldSeeds=OLD, legacy=past, **main, confirm=check)


def publish(data):
    cases = [dict(name="先得分再取证", seed=11, world=4, goal=[8, 7]),
             dict(name="创造机会却错过", seed=120, world=4, goal=[23, 18]),
             dict(name="风险改变选择", seed=31, world=4, goal=[26, 15]),
             dict(name="同开场 A · 停顿", seed=34, world=4, goal=[22, 25]),
             dict(name="同开场 B · 匀速", seed=34, world=1, goal=[22, 25])]
    demo = run_experiment(44, 4, [23, 17])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
