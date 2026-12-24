"""第52课。训练、校准、两批新开场按种子分开，旧题只重放正常分支。"""
from contextlib import closing
import json

import torch

import lesson52_net as net
import lesson52_world as world
from experiment import RUNS
from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, bundle, join
from lesson46 import frozen
from lesson46_eval import OLD
from lesson50_world import FAULTS, disturbance
from lesson51_eval import CHECK as PRIOR_CHECK, TEST as PRIOR_TEST
from lesson51_report import _counts
from lesson52_plan import POLICIES
from lesson52 import NETWORK, REPORT, run_experiment

TRAIN = tuple(range(52031, 52037))
CAL = (52011, 52012)
TEST = (52101, 52102, 52103)
CHECK = (52201, 52202, 52203)


def dataset(seed, history=False):
    op, walls, _ = bundle(N, seed)
    if history:
        return op, walls[4*N:5*N]
    return tuple(z.repeat(6, 1) for z in op), walls


def train(models, controllers, gpu):
    parts = [world.teach(models[i % 3], controllers, *dataset(s), gpu) for i, s in enumerate(TRAIN)]
    return net.fit(**join(parts))


@torch.no_grad()
def collect(models, controllers, gpu, seed, model, margin, history=False):
    pause_only = history or seed in PRIOR_TEST+PRIOR_CHECK
    op, walls = dataset(seed, pause_only)
    prep = world.prepare(models, controllers, op, walls, gpu)
    d = world.decide(model, prep, gpu, margin)
    scene = torch.arange(len(walls))//N if not pause_only else torch.full((N,), 4)
    truth = torch.where(scene == 5, torch.where(walls[:, 3] > 0, 2, 1), scene)
    event = [v.repeat(len(walls)//N) for v in disturbance(N, seed, 0 if history else None)]
    real = world.execute(models, controllers, op, walls, truth, d["actions"], event, gpu, history)
    # 同开场的正常与受扰执行只做一次前两推决策。安全组必须原样执行旧方案或网络方案。
    take = torch.where(d["veto"], 0, 3)
    for v in real.values():
        assert torch.equal(v[:, :, -1], v[torch.arange(len(walls)), :, take])
    assert torch.equal(d["actions"][:, -1], d["actions"][torch.arange(len(walls)), take])
    assert d["actions"][..., :2].norm(dim=-1).max() <= 1.40001
    assert real["last"][..., :2].norm(dim=-1).max() <= 1.40001
    assert ((0 <= d["actions"][..., 2]) & (d["actions"][..., 2] <= 16)).all()
    assert ((48 <= real["last"][..., 2]) & (real["last"][..., 2] <= 64)).all()
    zero = event[0] == 2
    for k in ("strict", "hit", "kind"):
        z = real[k][zero, 1]
        assert torch.equal(z, z[:, :1].expand_as(z))
    return dict(**d, **real, scene=scene, fault=event[0], truth=truth)


@torch.no_grad()
def diagnose(models, controllers, gpu, seed, d):
    """仅限幅停顿题。封存正式结果后，在同一真实干扰下复盘六条常规和六条网络候选。"""
    ids = ((d["scene"] == 4) & (d["fault"] == 1)).nonzero().flatten()
    op, wall = dataset(seed)
    event = [v[ids % N] for v in disturbance(N, seed)]
    commands = torch.cat([d["pools"][ids, 2], d["pools"][ids, 3, 1:]], 1)
    result = world.execute(models, controllers, tuple(v[ids] for v in op), wall[ids], d["truth"][ids],
                           commands, event, gpu)
    for k in ("strict", "hit", "kind"):
        for g in (0, 1, 2, 3, 5):
            c = d["choice"][ids, g]
            j = torch.where(c > 0, c+6, c) if g >= 3 else c
            picked = result[k][torch.arange(len(j)), :, j]
            assert torch.equal(picked, d[k][ids, :, g])
    return {k: result[k][:, 1] for k in ("strict", "hit")}


def calibrate(d):
    """仅用校准开场。比较保留原方案和按分差放行，观察两种实际执行的得失。"""
    grid = []
    g = d["gap"]
    pause = d["scene"] == 4
    for margin in (0., .02, .04, .06, .08, .10, .125, .15, .20, .25):
        switch = ((d["advantage"] >= margin) & (d["proposed"][:, 3] != 0) &
                  (g[:, 0] >= 0) & (g[:, 1] >= 0) & (g[:, 3] >= -.03))
        def take(k):
            t = d[k]
            return torch.where(switch[:, None], t[..., 3], t[..., 0])
        passed, hits = take("strict"), take("hit")
        base = d["strict"][:, 0, 0]
        losses = int((base & ~passed[:, 0]).sum())
        eligible = losses <= int(.045*pause.sum())
        value = .85*passed[pause].float().mean()+.15*hits.float().mean()
        grid.append(dict(margin=margin, losses=losses, eligible=eligible, value=float(value),
                         changed=int(switch[pause].sum()), strict=passed.sum(0).tolist(), hits=hits.sum(0).tolist()))
    best = max((r for r in grid if r["eligible"]), key=lambda r: (r["value"], -r["losses"], r["margin"]))
    return best["margin"], grid


def summary(w, d, detail=False):
    rows = []
    for i in range(len(POLICIES)):
        clean = _counts(d, i, 0, slice(None))
        rows.append(dict(clean=clean, shock=_counts(d, i, 1, d["fault"] != 0),
                         byFault=[_counts(d, i, 1, d["fault"] == f) for f in (1, 2, 3)],
                         loss45=clean["lost"], gain45=clean["gained"],
                         change=int((d["choice"][:, i] != 0).sum()),
                         veto=int(d["veto"].sum()) if i == 5 else 0))
    keys = ("truth", "fault", "strict", "hit", "kind", "choice", "veto")
    out = dict(world=w, n=len(d["fault"]), rows=rows, audit={k: d[k].tolist() for k in keys})
    if detail:
        # 1、2 共用普通候选，3、5 共用网络候选，4 用破坏连接后的提案。
        out["decisions"] = {k: d[k].tolist() for k in ("actions", "last", "advantage", "gap")}
        for k in ("pools", "short", "scores", "total"):
            out["decisions"][k] = d[k][:, [2, 3, 4]].tolist()
    return out


def package(model, grid, device, run, audit):
    old = run(OLD)
    ref = json.loads((RUNS / "lesson45.json").read_text("utf8"))["stats"][4]["audit"]
    for k in ("strict", "hit", "kind"):
        original = torch.tensor(ref[k])[torch.arange(len(old[k])), torch.tensor(ref["choice"][3])]
        assert torch.equal(old[k][:, 0, 0], original)
    def batch(seeds):
        d = run(seeds)
        groups = [summary(w, {k: v[d["scene"] == w] for k, v in d.items()}, w == 4) for w in range(6)]
        checks = join([audit(i, s, {k: v[6*N*i:6*N*(i+1)] for k, v in d.items()})
                       for i, s in enumerate(seeds)])
        return dict(seeds=seeds, stats=groups[:5], twin=groups[5],
                    limited={k: v.tolist() for k, v in checks.items()})
    prior = []
    archive = json.loads((RUNS / "lesson51.json").read_text("utf8"))
    for seeds, source in ((PRIOR_TEST, archive), (PRIOR_CHECK, archive["confirm"])):
        d = run(seeds)
        before = source["stats"][4]
        assert d["fault"].tolist() == before["audit"]["fault"]
        g = summary(4, d)
        g["previous"] = before["rows"][-1]
        g["seeds"] = seeds
        prior.append(g)
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, n=N, device=device,
                trainSeeds=TRAIN, calibrationSeeds=CAL, margin=model["margin"], grid=grid,
                oldSeeds=OLD, legacy=summary(4, old), prior=prior, **batch(TEST), confirm=batch(CHECK))


def evaluate():
    models, controllers = teams(), frozen()
    with closing(GPU()) as gpu:
        model = train(models, controllers, gpu)
        def run(seeds):
            return join([collect(models[i], controllers, gpu, s, model, model.get("margin", .05),
                                 seeds == OLD) for i, s in enumerate(seeds)])
        margin, grid = calibrate(run(CAL))
        model.update(margin=margin, trainSeeds=TRAIN, calibrationSeeds=CAL)
        NETWORK.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
        return package(model, grid, gpu.device, run,
                       lambda i, s, d: diagnose(models[i], controllers, gpu, s, d))


def publish(data, demo=None):
    # 教学案例另取整数目标，独立于训练、校准和正式评测。
    cases = [dict(name=name, seed=s, world=4, goal=goal, fault=f) for name, s, goal, f in (
        ("网络救回", 82, [8, 19], 1), ("看到终局才选对", 95, [7, 10], 1),
        ("退路保住胜局", 62, [7, 10], 1), ("保护错失机会", 167, [7, 11], 1),
        ("限幅时改坏", 223, [22, 15], 1), ("同一推改成偏转", 223, [22, 15], 3))]
    if demo is None:
        demo = run_experiment(82, 4, [8, 19], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 separators=(",", ":"), allow_nan=False), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
