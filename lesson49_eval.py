"""第49课。固定后两推，按开场切分训练、校准与复测，并重放原题。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, join
from lesson46 import frozen
from lesson46_eval import OLD, collect
from lesson47_value import load as auditor
from lesson48 import REPORT as PREVIOUS
from lesson48_eval import TEST as PRE1, CHECK as PRE2
from lesson48_value import load as controller
from lesson49 import REPORT, run_experiment
from lesson49_report import evaluate as routes, options, summary
from lesson49_value import (POLICIES, assemble, calibrate, freeze, load, predict, save,
                            scores, select, train, training_pairs)

TRAIN = tuple(range(49031, 49037))
CAL = (49011, 49012, 49013)
TEST = (49101, 49102, 49103)
CHECK = (49201, 49202, 49203)


def decide(data, prior, nets, settings):
    # 首推只输入 x0，选好后才接入分支各自的观察。
    pred = predict(nets, data["x0"])
    info = scores(pred, settings)
    first = select(info)
    d = assemble(data, freeze(data, prior), first)
    return d, pred, info


def replay(data, archive, prior, nets, settings):
    part = {k: v.view(-1, 2, N, *v.shape[1:])[:, 0].flatten(0, 1) for k, v in data.items()}
    d, _, _ = decide(part, prior, nets, settings)
    old = {k: torch.tensor(v) for k, v in archive["audit"].items()}
    for k in ("kind", "truth", "strict", "hit", "same"):
        assert torch.equal(d[k], old[k]), k
    # 改首推后第16帧的接手者也要跟随改变，历史比对仅核对真实走过的路径。
    now, before = routes(d), routes(old)
    for current, saved in ((now[0], before[0]), (now[1], before[-1])):
        assert torch.equal(current["choice"], saved["choice"])
    return summary(4, d)


def fallback(data):
    """如果原选第二推被取消，均匀改用其他不同的第二推，末推仍交给各组自己。"""
    ids = torch.arange(len(data["truth"]))
    viable, robust = options(data)
    count = data["unique1"].sum(-1)
    results = []
    for r in routes(data)[1:]:
        first = r["choice"][:, 0]
        idx = ids, first
        left = count[idx]-1
        passed = robust[idx]-r["strict"].long()
        assert ((0 <= passed) & (passed <= left)).all()
        results.append(dict(noOther=int((left == 0).sum()), backup=int((passed > 0).sum()),
                            expected=float((passed.double()/left.clamp_min(1)).mean()),
                            stuck=int((viable[idx] == 0).sum())))
    return results


def cross(data, prior, normal):
    """固定首推向量，再只交换起始接手者。四格结果只分析，不反馈给网络。"""
    first = normal["c0"][:, 2:4]
    changed = assemble(data, freeze(data, prior, swap=True), first)
    a, b = routes(normal)[2:4]
    c, d = routes(changed)[2:4]

    def cell(r, matched):
        return dict(strict=int(r["strict"].sum()), hits=int(r["hit"].sum()),
                    flipped=int((r["strict"] != matched["strict"]).sum()))
    return [[cell(a, a), cell(c, a)], [cell(d, b), cell(b, b)]]


def diagnostic(data, info):
    """只检查停顿题。区分两条计划的分差很小与真正因纠错奖励改变首推。"""
    res = routes(data)
    a, b, base, protect, final = res[2:]
    weak = info["uncertain"]
    different = a["strict"] != b["strict"]
    change = final["choice"][:, 0] != protect["choice"][:, 0]
    assert not (change & ~weak).any()
    rows = []
    for mask in (weak, ~weak):
        rows.append(dict(n=int(mask.sum()), canDiffer=int((mask & different).sum()),
                         valueRight=int((mask & different & base["strict"]).sum()),
                         finalRight=int((mask & different & final["strict"]).sum())))
    return dict(weak=rows[0], clear=rows[1], changed=int(change.sum()),
                gained=int((final["strict"] & ~protect["strict"]).sum()),
                lost=int((protect["strict"] & ~final["strict"]).sum()))


def report(seeds, data, prior, nets, settings, device):
    d, pred, info = decide(data, prior, nets, settings)
    # 神经网络在指定设备上独立重算，连同分数阈值后的离散选择一起比对。
    other = predict(nets.to(device), data["x0"])
    nets.cpu()
    alt = select(scores(other, settings))
    verification = dict(maxError=float((pred-other).abs().max()),
                        mismatches=int((alt != d["c0"][:, 2:]).sum()))
    world = torch.arange(len(d["truth"]))//N % 6
    first = d["c0"].view(-1, 6, N, len(POLICIES))
    assert torch.equal(first, first[:, :1].expand_as(first))
    pa, twin = world == 4, world == 5
    assert torch.equal(d["c1"][pa][d["same"][pa]], d["c1"][twin][d["same"][pa]])
    groups = [summary(w, {k: t[world == w] for k, t in d.items()}) for w in range(6)]
    pause = {k: t[pa] for k, t in d.items()}
    # 其余五种场地共享同一开场，不重复写五份网络输出。
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], predictions=pred[pa].tolist(),
                fallback=fallback(pause), cross=cross(data, prior, d), verification=verification,
                confidence=diagnostic(pause, {k: v[pa] for k, v in info.items()}))


def package(device, accelerator, grid, run_batch):
    nets, settings = load()
    old = json.loads(PREVIOUS.read_text("utf8"))
    prior = controller()
    assert list(OLD) == old["oldSeeds"]
    legacy = replay(run_batch(OLD), old["legacy"], prior, nets, settings)
    previous = []
    for seeds, batch in ((PRE1, old), (PRE2, old["confirm"])):
        assert list(seeds) == batch["seeds"]
        previous.append(replay(run_batch(seeds), batch["stats"][4], prior, nets, settings))
    assert [g["rows"][1]["lossAt"][0] for g in previous] == [23, 24]
    main = report(TEST, run_batch(TEST), prior, nets, settings, accelerator)
    check = report(CHECK, run_batch(CHECK), prior, nets, settings, accelerator)
    hardware = torch.cuda.get_device_name() if accelerator == "cuda" else "CPU"
    return dict(policies=POLICIES, worlds=WORLDS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                oldSeeds=OLD, priorSeeds=(PRE1, PRE2), device=f"{device} · 首推训练与复核 {hardware}",
                grid=grid, settings=settings, prior=previous, legacy=legacy, **main, confirm=check)


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with closing(GPU()) as gpu:
        models, controllers, review = teams(), frozen(), auditor()

        def run_batch(seeds):
            paired = seeds in (OLD, PRE1, PRE2)
            return join([collect(models[i % len(models)], controllers, seed, gpu, review, paired,
                                 track_options=True) for i, seed in enumerate(seeds)])

        prior = controller()
        training = run_batch(TRAIN)
        x, y = training_pairs(training, freeze(training, prior), N)
        nets = train(x, y, device).cpu()
        calibration = run_batch(CAL)
        settings, grid = calibrate(nets, calibration, freeze(calibration, prior), N)
        save(nets, settings)
        return package(gpu.device, device, grid, run_batch)


def publish(data):
    examples = [dict(name="纠错救回双目标", seed=80, world=4, goal=[22, 10]),
                dict(name="高估纠错能力", seed=31, world=4, goal=[26, 15]),
                dict(name="首推就走进死路", seed=77, world=4, goal=[10, 16]),
                dict(name="有路仍选错", seed=162, world=4, goal=[9, 18]),
                dict(name="保护分改变选择", seed=20, world=4, goal=[23, 10])]
    demo = run_experiment(292, 4, [7, 11])
    REPORT.write_text(json.dumps(dict(**data, cases=examples, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
