"""第47课。全树收集训练数据，校准后锁定策略，用新开场分组验证。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, join
from lesson46 import REPORT as PREVIOUS, frozen
from lesson46_eval import OLD, collect
from lesson46_value import load as planner
from lesson47 import REPORT, run_experiment
from lesson47_report import summary
from lesson47_value import POLICIES, calibrate, follow, load, save, take, train

TRAIN = tuple(range(47031, 47037))
CAL = (47011, 47012, 47013)
TEST = (47101, 47102, 47103)
CHECK = (47201, 47202, 47203)


def auc(p, bad):
    """正、负例配对。并列预测各计半分。"""
    if not bad.any() or bad.all():
        return None
    ref = p[~bad].sort().values
    pos = p[bad]
    lower = torch.searchsorted(ref, pos)
    upper = torch.searchsorted(ref, pos, right=True)
    return float((lower+upper).double().mean()/(2*len(ref)))


def diagnostic(data, stage, base):
    """只比较提议动作不同的前缀，每个前缀只计一次，不按策略实际访问频率加权。"""
    old, new = data[f"c{stage}"][..., :2].unbind(-1)
    different = old != new
    y = follow(data, stage, 1)
    actual = (take(y, new)-take(y, old))[..., 0][different]
    bad = actual < 0
    p = data[f"v{stage}"][different]
    risk = p[..., 1].mean(1)
    delta = p[..., 0]-p[..., 1]
    spread = delta.std(-1, unbiased=False)
    error = (delta.mean(-1)-actual).abs()
    order = spread.argsort(stable=True)
    count = len(order)//4

    def part(ids):
        return dict(n=len(ids), err=float(error[ids].mean()), spread=float(spread[ids].mean()))

    def brier(pred):
        return float((pred-bad.float()).square().mean())

    return dict(n=len(p), losses=int(bad.sum()), baseRate=float(base), baseBrier=brier(base),
                singleBrier=brier(p[:, 0, 1]), meanBrier=brier(risk), auc=auc(risk, bad),
                low=part(order[:count]), high=part(order[-count:]),
                predictions=p.tolist())


def report(seeds, data, base):
    world = torch.arange(len(data["truth"]))//N % 6
    groups = [summary(w, {k: v[world == w] for k, v in data.items()}) for w in range(6)]
    risk = [diagnostic(data, i, base[i]) for i in range(3)]
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], risk=risk)


def legacy(data):
    pause = torch.arange(len(data["truth"]))//N % 2 == 0
    g = summary(4, {k: v[pause] for k, v in data.items()})
    g["audit"]["located"] = data["located"][pause].tolist()
    previous = json.loads(PREVIOUS.read_text("utf8"))
    assert previous["oldSeeds"] == list(OLD)
    for k, values in previous["legacy"]["audit"].items():
        current = torch.tensor(g["audit"][k])
        if k.startswith("c"):
            current = current[..., :2]
            values = torch.tensor(values)[..., [0, 3]]
        assert torch.equal(current, torch.as_tensor(values)), k
    assert g["rows"][1]["lostStrict"] == 62
    return g


def package(policy, device, setting, grid, past, main, check):
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                oldSeeds=OLD, device=device, fee=policy.fee, calibration=setting, grid=grid,
                legacy=legacy(past), **report(TEST, main, policy.panel.base),
                confirm=report(CHECK, check, policy.panel.base))


def evaluate():
    with closing(GPU()) as gpu:
        models, controllers, direct = teams(), frozen(), planner()
        def run(seeds, policy, old=False):
            return join([collect(models[i % len(models)], controllers, s, gpu, policy, old)
                         for i, s in enumerate(seeds)])
        panel = train(run(TRAIN, direct), N)
        setting, grid = calibrate(panel, run(CAL, direct), N)
        save(panel, setting["fee"])
        policy = load()
        return package(policy, gpu.device, setting, grid, run(OLD, policy, True),
                       run(TEST, policy), run(CHECK, policy))


def publish(data):
    examples = [dict(name="改道赢下两项", seed=93, world=4, goal=[6, 17]),
                dict(name="保守错过机会", seed=16, world=4, goal=[22, 23]),
                dict(name="五网纠正单网", seed=217, world=4, goal=[26, 8]),
                dict(name="两条路都赢，组合却输", seed=84, world=4, goal=[10, 7]),
                dict(name="旧题仍会改坏", seed=6, world=4, goal=[22, 14])]
    demo = run_experiment(44, 4, [23, 17])
    REPORT.write_text(json.dumps(dict(**data, cases=examples, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
