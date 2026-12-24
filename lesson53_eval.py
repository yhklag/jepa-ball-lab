"""第53课。先拟合训练和校准开场，再在新题上锁定完整排名，最后重放所有停顿候选。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, join
from lesson46 import frozen
from lesson50_world import FAULTS, disturbance
from lesson51_report import _counts
from lesson53 import NETWORK, REPORT, POLICIES, decide, run_experiment
from lesson53_value import calibration, fit
from lesson53_world import CAL, CHECK, OLD, TEST, TRAIN, forecasts, inputs, labels, outcomes


def training(observed, actual):
    assert torch.equal(observed["pool"], actual["pool"])
    return dict(x=observed["x"], **actual)


def train(get):
    train_data = join([get(i, s) for i, s in enumerate(TRAIN)])
    cal_data = join([get(i, s) for i, s in enumerate(CAL)])
    model = fit(train_data, cal_data)
    # 同一开场里，正常时只有 A 赢、受扰时只有 B 赢，给排序头的两条标签恰好相反。
    normal, shock = train_data["strict"].bool().unbind(1)
    reversals = (normal & ~shock).sum(1)*(shock & ~normal).sum(1)
    model.update(trainSeeds=TRAIN, calibrationSeeds=CAL, reversedPairs=int(reversals.sum()),
                 reversedOpenings=int((reversals > 0).sum()))
    NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    return model


def order_candidates(model, d):
    r = decide(model, d["x"], d["base"], d["matched"])
    return dict(**r, pool=d["pool"], proxy=d["proxy"], simple=d["simple"], preview=d["preview"])


@torch.no_grad()
def execute(models, controllers, seed, gpu, r):
    history = seed in OLD
    op, wall = inputs(seed, history)
    n = len(wall)
    scene = torch.full((N,), 4) if history else torch.arange(n)//N
    truth = torch.where(scene == 5, torch.where(wall[:, 3] > 0, 2, 1), scene)
    events = [v.repeat(n//N) for v in disturbance(N, seed, 0 if history else None)]
    # 严格任务只在停顿题上定义。其他场地只用执行各组实际选中的指令，按开场聚合。
    choice = r["order"][:, :, 0]
    selected = torch.zeros(n, 7, dtype=torch.bool).scatter_(1, choice, True)
    selected[scene == 4] = True
    a, j = selected.nonzero(as_tuple=True)
    key = a % N*42+j*6+a//N
    perm = key.argsort()
    a, j = a[perm], j[perm]
    raw = outcomes(models, controllers, tuple(v[a] for v in op), wall[a], truth[a],
                   r["pool"][a, j, None], [v[a] for v in events], gpu, normal_only=history)
    result = dict(scene=scene, fault=events[0], truth=truth, choice=choice, **r)
    for k, v in raw.items():
        t = v.new_zeros((n, 7, 2))
        t[a, j] = v[..., 0] if not history else v[..., 0].expand(-1, 2)
        result[k] = t[torch.arange(n)[:, None], choice].transpose(1, 2)
        if k != "kind":
            result["all_"+k] = t.transpose(1, 2)
    return result


def counts(d, group, branch, mask):
    r = _counts(d, group, branch, mask)
    winners = d["all_strict"][mask, branch]
    ordered = winners.gather(1, d["order"][mask, group])
    top = ordered[:, :3].sum(0).tolist()
    assert top[0] == r["strict"]
    r.update(available=int(winners.any(1).sum()), top=top, picked=top[0])
    return r


def summary(w, d):
    rows = []
    for i in range(len(POLICIES)):
        clean = counts(d, i, 0, slice(None))
        rows.append(dict(clean=clean, shock=counts(d, i, 1, d["fault"] != 0),
                         byFault=[counts(d, i, 1, d["fault"] == f) for f in (1, 2, 3)],
                         change=int((d["choice"][:, i] != 0).sum()), gain45=clean["gained"],
                         loss45=clean["lost"], veto=int((d["choice"][:, 4] != d["choice"][:, 5]).sum())
                         if i == 5 else 0))
    keys = ("truth", "fault", "choice", "strict", "kind", "hit")
    if w == 4:
        keys += ("all_strict", "all_hit", "order", "pool", "scores", "proxy", "preview", "simple", "prob", "raw")
    return dict(world=w, rows=rows, n=len(d["fault"]), audit={k: d[k].tolist() for k in keys})


def report(seeds, get):
    d = join([get(i, s) for i, s in enumerate(seeds)])
    groups = []
    for w in range(6):
        g = {k: v[d["scene"] == w] for k, v in d.items()}
        groups.append(summary(w, g))
        if w == 4:
            checks = dict(before=calibration(g["raw"], g["all_strict"]),
                          after=calibration(g["prob"], g["all_strict"]))
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], calibration=checks)


def leaders(strict, order):
    ordered = strict.gather(1, order)
    return dict(top=ordered[:, :3].sum(0).tolist(), available=int(strict.any(1).sum()))


@torch.no_grad()
def previous(model, models, controllers, gpu):
    """只复用已存七条路线的真实判定。模型在预演前看不到判定和限幅强度。"""
    archive = json.loads((REPORT.parent/"lesson52.json").read_text("utf8"))
    comparisons = []
    for b in (archive, archive["confirm"]):
        group = b["stats"][4]
        limited = torch.tensor(group["audit"]["fault"]) == 1
        pool = torch.tensor(group["decisions"]["pools"])[:, 1]
        scores = torch.tensor(group["decisions"]["total"])[:, 1][limited]
        blocks = []
        for i, seed in enumerate(b["seeds"]):
            idx = limited[i*N:(i+1)*N]
            op, wall = inputs(seed, True)
            blocks.append(forecasts(models[i], controllers, tuple(x[idx] for x in op), wall[idx],
                                    gpu, recorded=pool[i*N:(i+1)*N][idx]))
        d = join(blocks)
        torch.testing.assert_close(d["base"], scores, atol=2e-6, rtol=0)
        r = order_candidates(model, d)
        strict = torch.tensor(b["limited"]["strict"])[:, [0, 7, 8, 9, 10, 11, 12]]
        comparisons.append(dict(seeds=b["seeds"], order=r["order"].tolist(),
                                rows=[leaders(strict, order) for order in r["order"].unbind(1)]))
    return comparisons


def package(model, device, get, prior):
    old = join([get(i, s) for i, s in enumerate(OLD)])
    expected = json.loads((REPORT.parent/"lesson45.json").read_text("utf8"))["stats"][4]["audit"]
    for k in ("hit", "kind", "strict"):
        actual = old[k][:, 0, 0]
        ref = torch.tensor(expected[k])[torch.arange(len(actual)), torch.tensor(expected["choice"][3])]
        assert torch.equal(actual, ref)
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, device=device, n=N, prior=prior,
                trainSeeds=TRAIN, calibrationSeeds=CAL, oldSeeds=OLD, margin=model["margin"],
                legacy=summary(4, old), **report(TEST, get), confirm=report(CHECK, get))


def evaluate():
    models, controllers = teams(), frozen()
    with closing(GPU()) as gpu:
        def observe(i, s):
            return forecasts(models[i % 3], controllers, *inputs(s, s not in TEST+CHECK), gpu)

        def examples(i, s):
            return training(observe(i, s), labels(models[i % 3], controllers, s, gpu))

        model = train(examples)

        def run(i, s):
            ranked = order_candidates(model, observe(i, s))
            return execute(models[i], controllers, s, gpu, ranked)

        return package(model, gpu.device, run, previous(model, models, controllers, gpu))


def publish(data, demo=None):
    cases = [dict(name=name, seed=s, world=4, goal=goal, fault=f) for name, s, goal, f in (
        ("第一和第二", 22, [26, 16], 1),
        ("唯一的过关路线", 13, [23, 12], 1),
        ("同一开场 · 正常", 75, [23, 11], 0),
        ("同一开场 · 限幅", 75, [23, 11], 1),
        ("预演换控制器", 38, [22, 22], 1))]
    if demo is None:
        demo = run_experiment(57, 4, [23, 8], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
