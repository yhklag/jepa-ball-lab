"""第 44 课。成对生成六种环境，按开场整组隔离，再打散局序。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson43_plan import GPU
from lesson44 import (POLICIES, REPORT, WORLDS, exam, prepare, referee, replay, run_experiment, uniform)
from lesson44_report import merge_all, summary
from lesson44_value import calibrate, decide, fit, load, save

CAL = (44011, 44012, 44013)
N = 128
TRAIN = tuple(range(44031, 44040))
TEST = (44101, 44102, 44103)
CHECK = (44201, 44202, 44203)
OLD = (43101, 43102, 43103)


def bundle(n, seed):
    op, pause = exam(n, seed, 4)
    walls = [exam(n, seed, w)[1] for w in range(4)]+[pause, uniform(pause)]
    order = torch.randperm(6*n, generator=torch.Generator().manual_seed(4400000+seed))
    return op, torch.cat(walls), order


def join(blocks, order=None):
    result = {k: torch.cat([part[k] for part in blocks]) for k in blocks[0]}
    return result if order is None else {k: v[order] for k, v in result.items()}


@torch.no_grad()
def collect(seeds, models, gpu, decide=None, slots=17):
    """先封存各组选择，随后才把同一局面的三个副本交给裁判。"""
    inputs, results, choices, prefixes = [], [], [], []
    for i, seed in enumerate(seeds):
        op, walls, order = bundle(N, seed)
        x_parts, y_parts, tracks = [], [], []
        predicted = [[] for _ in POLICIES]
        for idx in order.split(N):
            start = tuple(t[idx % N] for t in op)
            wall = walls[idx]
            x, prefix = prepare(models[i % len(models)], start, wall, gpu, slots)
            if decide is not None:
                for group, decision in zip(predicted, decide(x), strict=True):
                    group.append(decision)
            logs = [replay(start, wall, prefix, j) for j in range(3)]
            truth = torch.where(idx//N == 5, torch.where(wall[:, 3] > 0, 2, 1), idx//N)
            y = referee(start, wall, truth, logs)
            x_parts.append(x)
            y_parts.append(y)
            tracks.append(prefix[-1])
        restore = order.argsort()
        inputs.append(join(x_parts, restore))
        results.append(join(y_parts, restore))
        prefix = torch.cat(tracks)[restore]
        prefixes.append((prefix[4*N:5*N]-prefix[5*N:]).abs().amax((1, 2)) <= 1e-5)
        if decide is not None:
            choices.append([join(group, restore) for group in predicted])
        print(seed, "三条路线严格通过", results[-1]["strict"].sum(0).tolist(), flush=True)
    by_policy = [join(parts) for parts in zip(*choices, strict=True)] if choices else []
    return join(inputs), join(results), by_policy, torch.cat(prefixes)


@torch.no_grad()
def legacy(models, gpu, choose):
    parts, predictions = [], []
    for model, seed in zip(models, OLD, strict=True):
        op, pause = exam(N, seed, 4)
        wall = uniform(pause)
        x, prefix = prepare(model, op, wall, gpu)
        predictions.append(choose(x))
        logs = [replay(op, wall, prefix, j) for j in range(3)]
        parts.append(referee(op, wall, torch.where(wall[:, 3] > 0, 2, 1), logs))
    rows = summary(5, join(parts), [join(ds) for ds in zip(*predictions, strict=True)])
    assert rows["rows"][0]["hits"] == 155
    return rows


def report(seeds, x, y, decisions, paired):
    ids = torch.arange(len(y["hit"]))
    group = (ids//N) % 6
    groups = []
    for w in range(6):
        def select(d):
            return {k: v[group == w] for k, v in d.items()}
        groups.append(summary(w, select(y), [select(d) for d in decisions]))
    pause = group == 4
    equal = torch.stack([(v[pause] == v[group == 5]).flatten(1).all(1)
                         for v in (x["routes"], x["context"])]).all(0)
    c = decisions[-1]["choice"]
    assert torch.equal(c[pause][equal], c[group == 5][equal])
    strict = y["strict"][pause]
    chosen = strict[torch.arange(len(strict)), c[pause]]
    near_hits = y["hit"][ids[group == 5], c[group == 5]]
    missed = strict.any(1) & ~chosen
    loss = y["regret"][ids[pause], c[pause]][missed]
    predicted = decisions[-1]["regret"][ids[pause], c[pause]][missed]
    # 两个世界决策输入相同，而且三条路里没有一条能在停顿题过审、又在近速题得分。
    conflict = equal & strict.any(1) & ~(strict & y["hit"][group == 5]).any(1)
    # 事后消融。让固定公式也能看到兼顾路线，单独估计扩大动作集的作用。
    r = x["routes"]
    raw = .9*r[..., 2]+.1*r[..., 4]+.2*r[..., 3]
    hand = (raw >= raw.amax(1, keepdim=True)-1e-6).long().argmax(1)
    rule = dict(strict=int(y["strict"][ids, hand].sum()), hits=int(y["hit"][ids, hand].sum()),
                nearHits=int(y["hit"][ids[group == 5], hand[group == 5]].sum()),
                choices=hand.tolist())
    return dict(seeds=seeds, rule=rule, stats=groups[:5], twin=groups[5], totals=merge_all(groups[:5], groups[5]),
                same48=int(paired.sum()), sameInputs=int(equal.sum()), sameChoice=int((c[pause] == c[group == 5]).sum()),
                oracleStrict=int(strict.any(1).sum()), missed=int(missed.sum()),
                missedSame=int((missed & equal).sum()), conflict=int(conflict.sum()),
                missedRegret=float(loss.mean()) if len(loss) else None,
                missedPrediction=float(predicted.mean()) if len(loss) else None,
                bySeed=[dict(strict=int(chosen[j:j+N].sum()),
                             nearHits=int(near_hits[j:j+N].sum()))
                        for j in range(0, len(chosen), N)])


def train(models, gpu):
    x, y, _, _ = collect(TRAIN, models, gpu)
    net = fit(x, y)
    z, t, _, _ = collect(CAL, models, gpu)
    grid = calibrate(net, z, t, N)
    save(net)
    return load(), grid


def evaluate():
    with closing(GPU()) as g:
        models = teams()
        net, grid = train(models, g)
        def choose(x):
            return decide(net, x)
        main = report(TEST, *collect(TEST, models, g, choose))
        check = report(CHECK, *collect(CHECK, models, g, choose))
        coarse = report(TEST, *collect(TEST, models, g, choose, slots=5))
        past = legacy(models, g, choose)
        return package(net, grid, g.device, main, check, coarse, past)


def package(net, grid, device, main, check, coarse, past):
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                device=device, price=float(net.price), grid=grid, oldSeeds=OLD, legacy=past,
                **main, confirm=check, coarse=coarse)


def publish(data):
    cases = [dict(name="进球却错过证据", seed=46, world=4, goal=[24, 13]),
             dict(name="兼顾也能两全", seed=48, world=4, goal=[24, 18]),
             dict(name="三条路都没查清", seed=29, world=4, goal=[22, 19]),
             dict(name="匀速场的漏球", seed=89, world=1, goal=[23, 20]),
             dict(name="先得分再取证", seed=15, world=4, goal=[7, 18])]
    demo = run_experiment(3, 4, [7, 23])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
