"""第 46 课。各环境打散执行，按同一开场还原两种首推的成对观察。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, bundle, join
from lesson46 import POLICIES, REPORT, frozen, run_experiment, tree
from lesson46_report import evaluate as routes, summary
from lesson46_value import fit, load, save

TRAIN = tuple(range(46031, 46037))
CAL = (46011, 46012, 46013)
TEST = (46101, 46102, 46103)
CHECK = (46201, 46202, 46203)
OLD = (45101, 45102, 45103)


def collect(models, controllers, seed, gpu, policy=None, legacy=False, n=N, track_options=False):
    op, walls, order = bundle(n, seed)
    if legacy:
        order = order[order >= 4*n]
    chunk = []
    for ids in order.split(6*n):
        start = tuple(v[ids % n] for v in op)
        wall = walls[ids]
        truth = torch.where(ids//n == 5, torch.where(wall[:, 3] > 0, 2, 1), ids//n)
        chunk.append(tree(models, controllers, start, wall, truth, gpu, policy, track_options=track_options))
    result = join(chunk, order.argsort())
    pa, twin = slice(-2*n, -n), slice(-n, None)
    x = result["x1"]
    same = (x[pa] == x[twin]).flatten(2).all(2)
    result["same"] = same.repeat(len(order)//n, 1)
    assert torch.equal(result["x0"][pa], result["x0"][twin])
    if policy:
        assert torch.equal(result["c0"][pa], result["c0"][twin])
        assert torch.equal(result["c1"][pa][same], result["c1"][twin][same])
    print(seed, "同输入", same.sum(0).tolist(), "有解", result["strict"].flatten(2).any(-1).sum(0).tolist())
    return result


def diagnosis(group, data):
    group["audit"]["located"] = data["located"].tolist()
    results = routes(data)
    old = results[0]
    f, s = old["choice"][:, :2].T
    ids = torch.arange(len(old["score"]))
    group["ceiling"] = int(data["strict"].flatten(1).any(1).sum())
    missed = old["available"] & ~old["strict"]
    for i, (row, r) in enumerate(zip(group["rows"], results, strict=True)):
        t = data["c2"][ids, f, s, i]
        fixed = data["strict"][ids, f, s, t]
        row["fixedPrefixRecovered"] = int((missed & fixed).sum())
        row["fixedPrefixLost"] = int((old["strict"] & ~fixed).sum())
        a = r["choice"][:, 0]
        row.update(active=int(a.sum()), located=int(data["located"][ids, a].sum()),
                   split=int((old["same16"] & ~r["same16"]).sum()),
                   merged=int((~old["same16"] & r["same16"]).sum()),
                   recovered=int((missed & r["strict"]).sum()),
                   created=int((~old["available"] & r["strict"]).sum()))
    return group


def totals(result):
    by_world = result["hit"].reshape(-1, 6, N).sum((0, 2)).tolist()
    return dict(hits=sum(by_world), byWorld=by_world, worst=min(by_world),
                strict=int(result["strict"].sum()), available=int(result["available"].sum()),
                falsePause=int((result["kind"].reshape(-1, 6, N)[:, 5] == 4).sum()))


def report(seeds, data):
    group = torch.arange(len(data["truth"]))//N % 6
    groups = []
    for w in range(6):
        part = {k: v[group == w] for k, v in data.items()}
        g = summary(w, part)
        groups.append(diagnosis(g, part) if w == 4 else g)

    # 固定首推为主动探测，隔离后两推的收益。再从完整系统中逐个撤回新策略。
    fixed = dict(data, c0=data["c0"].clone())
    fixed["c0"][:, 2:] = data["c0"][:, 1:2]
    revert = []
    for stage in range(3):
        key = f"c{stage}"
        trial = {**data, key: data[key].clone()}
        trial[key][..., 3] = data[key][..., 0]
        revert.append(totals(routes(trial)[3]))
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5],
                totals=[totals(r) for r in routes(data)], fixedFirst=[totals(r) for r in routes(fixed)[1:]],
                revert=revert)


def legacy(data):
    old = json.loads(REPORT.with_name("lesson45.json").read_text("utf8"))
    assert list(OLD) == old["seeds"]
    a = old["stats"][4]["audit"]
    part = {k: v[torch.arange(len(v))//N % 2 == 0] for k, v in data.items()}
    g = diagnosis(summary(4, part), part)
    base = routes(part)[0]
    for key in ("kind", "hit", "strict", "available"):
        assert base[key].tolist() == [row[j] for row, j in zip(a[key], a["choice"][3], strict=True)], key
    assert g["rows"][0]["same16"] == old["same16"]
    return g


def package(settings, device, past, main, check):
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                settings=settings, device=device, oldSeeds=OLD, legacy=past, **main, confirm=check)


def evaluate():
    with closing(GPU()) as gpu:
        models, controllers = teams(), frozen()
        def run(seeds, policy=None, old=False):
            return join([collect(models[i % len(models)], controllers, s, gpu, policy, old)
                         for i, s in enumerate(seeds)])
        net, settings = fit(run(TRAIN), run(CAL), N)
        save(net)
        net = load()
        past = legacy(run(OLD, net, True))
        main = report(TEST, run(TEST, net))
        check = report(CHECK, run(CHECK, net))
        return package(settings, gpu.device, past, main, check)


def publish(data):
    cases = [dict(name="首推走错，还有救吗", seed=6, world=4, goal=[22, 14]),
             dict(name="只换末推挽回证据", seed=18, world=4, goal=[6, 10]),
             dict(name="第二推决定输赢", seed=32, world=4, goal=[7, 16]),
             dict(name="同开场 A · 停顿", seed=5, world=4, goal=[24, 11]),
             dict(name="同开场 B · 匀速", seed=5, world=1, goal=[24, 11])]
    demo = run_experiment(93, 4, [6, 17])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
