"""第48课。分开统计历史复盘、两批新题、额外救回和新增损失。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, join
from lesson46 import frozen
from lesson46_eval import OLD, collect
from lesson47 import REPORT as PREVIOUS
from lesson47_eval import TEST as PRE1, CHECK as PRE2
from lesson47_value import load as auditor
from lesson48 import REPORT, run_experiment
from lesson48_report import evaluate as outcomes, summary
from lesson48_value import POLICIES, calibrate, compare, load, predictions, run, save, targets, train, visible

TRAIN = tuple(range(48031, 48037))
CAL = (48011, 48012, 48013)
TEST = (48101, 48102, 48103)
CHECK = (48201, 48202, 48203)


def decisions(data, model, settings):
    x = visible(data)
    pred = predictions(x, model)
    choices = run(x, pred, settings)
    for i in range(3):
        assert torch.equal(choices[f"c{i}"][..., :3], x[f"c{i}"][..., [0, 1, 5]])
    return {**data, **choices}, pred


def switches(g, data):
    ids = torch.arange(g["n"])
    results = outcomes(data)
    old, locked = results[0], results[3]
    for i, (r, row) in enumerate(zip(results, g["rows"], strict=True)):
        a, b = r["choice"][:, :2].T
        root = data["source0"][:, i]
        mid = data["source1"][ids, a, i]
        last = data["source2"][ids, a, b, i]
        lost = old["strict"] & ~r["strict"]
        first_diff = (old["choice"] != r["choice"]).int().argmax(1)
        row.update(switches=[int((root != mid).sum()), int((mid != last).sum())],
                   reversed=int(((root != mid) & (mid != last)).sum()),
                   lossAt=torch.bincount(first_diff[lost], minlength=3).tolist(),
                   lostNoSwitch=int((lost & (root == mid) & (mid == last)).sum()),
                   gainedVsLock=int((r["strict"] & ~locked["strict"]).sum()),
                   lostVsLock=int((locked["strict"] & ~r["strict"]).sum()))
    for i in range(3):
        key = f"source{i}"
        g["audit"][key] = data[key].tolist()
    return g


def group(world, data, mask):
    part = {k: v[mask] for k, v in data.items()}
    return switches(summary(world, part), part)


def replay(data, model, settings, archive):
    # 历史重放只生成停顿和近速配对。逐局比对三个冻结策略及完整动作树。
    d, _ = decisions(data, model, settings)
    mask = torch.arange(len(d["truth"]))//N % 2 == 0
    g = group(4, d, mask)
    for key in ("strict", "hit", "kind", "truth", "same", "c0", "c1", "c2"):
        now = d[key][mask]
        old = torch.tensor(archive["audit"][key])
        if key.startswith("c"):
            now, old = now[..., :3], old[..., [0, 1, 5]]
        assert torch.equal(now, old), key
    return g


def compare_memory(data, pred):
    # 在完全相同的可比较前缀上，评价新旧计划严格通过差值和进球差值。
    errors = []
    for stage in (1, 2):
        c = data[f"c{stage}"]
        changed = c[..., 0] != c[..., 1]
        actual = compare(targets(data, stage), c, stage)
        diff = (pred[stage-1]["diff"]-actual)[changed]
        errors.append(dict(n=len(diff), mse=diff.square().mean(0).tolist()))
    return errors


def report(seeds, data, model, masked, settings):
    d, pred = decisions(data, model, settings)
    world = torch.arange(len(data["truth"]))//N % 6
    groups = [group(w, d, world == w) for w in range(6)]
    a, b = world == 4, world == 5
    assert torch.equal(d["c0"][a], d["c0"][b])
    assert torch.equal(d["c1"][a][d["same"][a]], d["c1"][b][d["same"][a]])
    no_history, other = decisions(data, masked, settings)
    masked_results = outcomes(no_history)[-1]
    hits = masked_results["hit"].view(-1, 6, N).sum((0, 2))
    control = dict(strict=int(masked_results["strict"].sum()), hits=hits.tolist(),
                   fullError=compare_memory(data, pred), maskedError=compare_memory(data, other))
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], masked=control)


def package(device, grid, masked, run_batch):
    model, settings = load()
    previous = json.loads(PREVIOUS.read_text("utf8"))
    assert previous["oldSeeds"] == list(OLD)
    legacy = replay(run_batch(OLD), model, settings, previous["legacy"])
    prior = []
    for seeds, archive in ((PRE1, previous), (PRE2, previous["confirm"])):
        assert list(seeds) == archive["seeds"]
        prior.append(replay(run_batch(seeds), model, settings, archive["stats"][4]))
    assert [g["rows"][2]["broken"] for g in prior] == [6, 4]
    assert [g["rows"][2]["rescued"] for g in prior] == [6, 4]
    main = report(TEST, run_batch(TEST), model, masked, settings)
    check = report(CHECK, run_batch(CHECK), model, masked, settings)
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                oldSeeds=OLD, priorSeeds=(PRE1, PRE2), device=device, settings=settings, grid=grid,
                legacy=legacy, prior=prior, **main, confirm=check)


def evaluate():
    with closing(GPU()) as gpu:
        models, controllers, review = teams(), frozen(), auditor()
        def run_batch(seeds):
            paired = seeds in (OLD, PRE1, PRE2)
            return join([collect(models[i % len(models)], controllers, s, gpu, review, paired)
                         for i, s in enumerate(seeds)])
        training = run_batch(TRAIN)
        model, masked = train(training), train(training, memory=False)
        setting, grid = calibrate(model, run_batch(CAL), review.fee, N)
        save(model, setting["settings"])
        return package(gpu.device, grid, masked, run_batch)


def publish(data):
    examples = [dict(name="切换救回双败局", seed=271, world=4, goal=[23, 15]),
                dict(name="切换拆坏双胜局", seed=285, world=4, goal=[25, 20]),
                dict(name="坚持错过验证", seed=141, world=4, goal=[24, 8]),
                dict(name="取证还是进球", seed=18, world=4, goal=[6, 10]),
                dict(name="定位后仍会换错", seed=118, world=4, goal=[8, 22])]
    demo = run_experiment(84, 4, [10, 7])
    REPORT.write_text(json.dumps(dict(**data, cases=examples, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
