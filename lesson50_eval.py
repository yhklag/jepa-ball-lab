"""第50课。按开场分离训练、校准、主测和复测。正常执行与故障共用首推、第二推决定。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, join
from lesson46_eval import OLD
from lesson49 import REPORT as PREVIOUS
from lesson49_eval import TEST as PRE1, CHECK as PRE2
from lesson49_report import evaluate as previous_routes
from lesson50 import REPORT, run_experiment
from lesson50_report import evaluate as routes, summary
from lesson50_value import POLICIES, calibrate, load, predict, prior, save, select, tail_choices, train
from lesson50_world import CAL, CHECK, FAULTS, TEST, TRAIN, collect, resources


def replay(d, archive, controller, nets, settings):
    """仅重放正常题。逐局复核旧版三推和裁判结果，再看原来那批改选。"""
    old = {k: torch.tensor(v) for k, v in archive["audit"].items()}
    original, *_, protect, ref = previous_routes(old)
    p = predict(d, controller, nets)
    d = dict(d, **select(d, p, settings))
    before, first, second, *_, final = routes(d)
    path = torch.stack([d["first"], before["mid"], before["tail"][:, 0]], 1)
    assert torch.equal(path, ref["choice"])
    for k in ("hit", "strict", "kind"):
        assert torch.equal(before[k][:, 0], ref[k]), k
    if d["old"].any():
        assert torch.equal(d["old"], original["strict"])
    d["old"] = original["strict"]
    changed = ref["choice"][:, 0] != protect["choice"][:, 0]
    now, then = final["strict"][:, 0], ref["strict"]
    won, lost = then & ~protect["strict"], ~then & protect["strict"]
    assert not ((won | lost) & ~changed).any()
    record = dict(changed=int(changed.sum()), won=int(won.sum()), lost=int(lost.sum()),
                  repaired=int((changed & now & ~then).sum()), damaged=int((changed & ~now & then).sum()),
                  savedLoss=int((lost & now).sum()), lostWin=int((won & ~now).sum()),
                  possible=int((lost & d["strict"][:, 0].any((-1, -2))).sum()),
                  afterMid=int((lost & before["available"][:, 0]).sum()),
                  either=int((lost & (first["strict"][:, 0] | second["strict"][:, 0])).sum()),
                  ids=changed.nonzero().flatten().tolist(), final=now[changed].tolist())
    return summary(4, d), record


def diagnose(d, pred):
    baseline, _, _, absolute, paired, normal, final = routes(d)
    pause = d["truth"] == 4
    stats = []
    for r in (absolute, paired):
        swap = pause & (d["owner"][:, len(stats)+3] != pred["base"])
        g, l = pred["delta"][swap, :2].sum(0)
        stats.append(dict(swaps=int(swap.sum()), expectedGain=float(g), expectedLoss=float(l),
                          won=int((swap & r["strict"][:, 0] & ~baseline["strict"][:, 0]).sum()),
                          lost=int((swap & ~r["strict"][:, 0] & baseline["strict"][:, 0]).sum())))
    # 三个关口。九格有路，实际所选第二推后有路，末推真的走通。
    recovery = []
    for fault in range(4):
        mask = pause if fault == 0 else pause & (d["fault"] == fault)
        ok = final["strict"][:, 1]
        possible = d["strict"][:, 1].any((-1, -2))
        available = final["available"][:, 1]
        uncorrected = paired["strict"][:, 1]
        saved = ok & ~uncorrected
        hit_before = final["hit"][:, 0]
        recovery.append(dict(n=int(mask.sum()), any=int((mask & possible).sum()),
                             left=int((mask & available).sum()), strict=int((mask & ok).sum()),
                             saved=int((mask & saved).sum()), lost=int((mask & ~ok & uncorrected).sum()),
                             rescuedClean=int((mask & saved & final["strict"][:, 0]).sum()),
                             fall=int((mask & ~uncorrected & final["strict"][:, 0]).sum()),
                             cleanHits=int((mask & hit_before).sum()),
                             retainedHits=int((mask & hit_before & final["hit"][:, 1]).sum()),
                             vsNormalWon=int((mask & ok & ~normal["strict"][:, 1]).sum()),
                             vsNormalLost=int((mask & ~ok & normal["strict"][:, 1]).sum())))
    return dict(handoff=stats, recovery=recovery)


def guard_audit(d, p):
    ids = torch.arange(len(d["truth"]))
    idx = ids, 1, d["mid"][:, 4]
    raw = tail_choices(d, p, 6, protect=False)[(*idx, d["owner"][:, 4])]
    correct = d["tail"][idx][:, 6]
    before = d["strict"][idx][ids, d["tail"][idx][:, 4]]
    rows = []
    for end in (raw, correct):
        y = d["strict"][idx][ids, end]
        rows.append(dict(strict=int(y.sum()), hits=int(d["hit"][idx][ids, end].sum()),
                         gain=int((y & ~before).sum()), loss=int((~y & before).sum())))
    return rows


def report(seeds, data, controller, nets, settings, device):
    p = predict(data, controller, nets)
    plan = select(data, p, settings)
    # 有 CUDA 时跨设备验证，CPU 模式用双精度复算四个网络的选择。
    other = predict(data, controller, nets.to(device) if device == "cuda" else nets.double())
    nets.cpu().float()
    alt = select(data, other, settings)
    err = max(float((p[k]-other[k]).abs().max()) for k in ("absolute", "delta", "normal", "mixed"))
    diff = sum(int((plan[k] != alt[k]).sum()) for k in ("owner", "mid", "tail"))
    assert diff == 0
    d = dict(data, **plan)
    world = torch.arange(len(d["truth"]))//N % 6
    for k in ("first", "fault", "ratio", "angle"):
        v = d[k].view(-1, 6, N)
        assert torch.equal(v, v[:, :1].expand_as(v))
    assert torch.equal(d["owner"][:, 4:5].expand(-1, 3), d["owner"][:, 4:])
    assert torch.equal(d["tail"][:, 0, :, 4:5].expand(-1, -1, 3), d["tail"][:, 0, :, 4:])
    groups = [summary(w, {k: t[world == w] for k, t in d.items()}) for w in range(6)]
    pause = world == 4
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], verification=dict(maxError=err, mismatches=diff),
                predictions={k: p[k][pause].tolist() for k in ("actions", "absolute", "delta")},
                diagnostics=diagnose(d, p), guard=guard_audit(d, p))


def package(device, accelerator, grid, run_batch):
    nets, settings = load()
    old = json.loads(PREVIOUS.read_text("utf8"))
    controller = prior.load()
    assert list(OLD) == old["oldSeeds"]
    legacy, _ = replay(run_batch(OLD), old["legacy"], controller, nets, settings)
    previous = []
    for seeds, batch in ((PRE1, old), (PRE2, old["confirm"])):
        assert list(seeds) == batch["seeds"]
        previous.append(replay(run_batch(seeds), batch["stats"][4], controller, nets, settings)[1])
    assert [(r["changed"], r["won"], r["lost"]) for r in previous] == [(19, 3, 4), (26, 1, 7)]
    main = report(TEST, run_batch(TEST), controller, nets, settings, accelerator)
    check = report(CHECK, run_batch(CHECK), controller, nets, settings, accelerator)
    hardware = torch.cuda.get_device_name() if accelerator == "cuda" else "CPU（双精度复核）"
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, n=N, trainSeeds=TRAIN, calibrationSeeds=CAL,
                oldSeeds=OLD, priorSeeds=(PRE1, PRE2), device=f"{device} · 接手与纠偏训练及复核 {hardware}",
                grid=grid, settings=settings, prior=previous, legacy=legacy, **main, confirm=check)


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with closing(GPU()) as gpu:
        models, tools = teams(), resources()

        def run_batch(seeds):
            history = seeds in (OLD, PRE1, PRE2)
            return join([collect(models[i % len(models)], tools, s, gpu, history, seeds not in (TRAIN, PRE1, PRE2))
                         for i, s in enumerate(seeds)])

        controller = prior.load()
        nets = train(run_batch(TRAIN), controller, device)
        calibration = run_batch(CAL)
        settings, grid = calibrate(calibration, predict(calibration, controller, nets), N)
        save(nets, settings)
        return package(gpu.device, device, grid, run_batch)


def publish(data):
    examples = [dict(name="限幅后救回", seed=54, world=4, goal=[7, 11], fault=1),
                dict(name="改道估错了", seed=173, world=4, goal=[25, 12], fault=0),
                dict(name="进球却丢了证据", seed=62, world=4, goal=[7, 10], fault=3),
                dict(name="偏转后恢复取证", seed=176, world=4, goal=[9, 22], fault=3),
                dict(name="失效后无解", seed=1, world=4, goal=[6, 7], fault=2)]
    demo = run_experiment(54, 4, [7, 11], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=examples, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
