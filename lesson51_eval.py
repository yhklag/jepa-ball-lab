"""第51课。冻结门槛后做七组配对比较。历史回放单列，不并入两批新开场。"""
from contextlib import closing
import json

import torch

import lesson50_eval as previous
import lesson50_value as controller
from lesson39_eval import teams
from lesson40_world import WORLDS
from lesson43_plan import GPU
from lesson44_eval import N, bundle, join
from lesson46_eval import OLD
from lesson50_report import evaluate as evaluate50
from lesson50_world import FAULTS, collect, disturbance, resources
from lesson51 import REPORT, run_experiment, MARGIN, THRESHOLD
from lesson51_plan import POLICIES
from lesson51_report import summary
from lesson51_world import batch, twins

CAL = (51011, 51012)
TEST = (51101, 51102, 51103)
CHECK = (51201, 51202, 51203)


def subset(source, seeds):
    if seeds in (previous.TEST, previous.CHECK):
        return {k: v[4*N:5*N] for k, v in source.items()}
    return source


def collect51(models, tools, seed, source, gpu, history=False):
    op, walls, _ = bundle(N, seed)
    if len(source["truth"]) == N:
        walls = walls[4*N:5*N]
    event = [v.repeat(len(walls)//N) for v in disturbance(N, seed, 0 if history else None)]
    assert torch.equal(event[0], source["fault"])
    return batch(models, tools, op, walls, source["truth"], source, event, gpu, MARGIN, THRESHOLD, history)


def attach(d, source):
    # 直到各组都已完成物理执行，才取出第50课评分进行比较。
    nets, cfg = controller.load()
    p = controller.predict(source, controller.prior.load(), nets)
    before = evaluate50(dict(source, **controller.select(source, p, cfg)))[-1]
    out = dict(d)
    for k in ("strict", "hit", "kind"):
        out[k] = torch.cat([before[k][..., None], d[k]], -1)
    for k in ("opens", "weak", "generated", "choice"):
        fill = torch.full_like(d[k][:, :1], -1 if k == "choice" else 0)
        out[k] = torch.cat([fill, d[k]], 1)
    return out


def validate(d):
    # 最后组只允许在两人都低分时增加候选，否则与两人组必须完全相同。
    assert torch.equal(d["opens"][:, -1], d["scores"][:, 1] > d["scores"][:, 0]+MARGIN)
    s = d["projected"][:, -1, :2]
    weak = (.5*s[..., 0]+.35*s[..., 1]+.15*s[..., 3]).amax(1) < THRESHOLD
    assert torch.equal(weak, d["weak"][:, -1])
    use = d["choice"][:, -1] == 2
    assert not (use & ~d["generated"][:, -1]).any()
    assert not (d["generated"][:, -1] & ~weak).any()
    for k in ("strict", "hit", "kind", "tail", "at"):
        assert torch.equal(d[k][~use, :, -1], d[k][~use, :, -2]), k
    for k in ("starts", "actions", "tail"):
        assert d[k].norm(dim=-1).max() <= 1.40001
    for k, low in (("at16", 16), ("at", 48)):
        assert ((low <= d[k]) & (d[k] <= low+16)).all()
    # 完全失效时，给定同一首推的各组从第48帧看到相同现场。
    mask = d["fault"] == 2
    for k in ("strict", "hit", "kind", "tail", "at"):
        for start in (0, 3):
            x = d[k][mask, 1, start+(1 if k in ("strict", "hit", "kind") else 0):]
            assert torch.equal(x[:, :3], x[:, :1].expand_as(x[:, :3])), k


def group(world, data):
    g = summary(world, data)
    if world == 4:
        # 六个新方案的决定，末推按正常/受扰分两列。保留最后一组四情景估计用于复核门槛。
        g["decisions"] = {k: data[k].tolist() for k in ("starts", "actions", "at16", "tail", "at", "scores")}
        g["decisions"]["projected"] = data["projected"][:, -1].tolist()
    return g


def counterfactual(d, twin):
    """两个人都失败才算第三路独有的救回。另计本来有人能过却采用第三路失败。"""
    offered = d["generated"][:, -1]
    used = d["choice"][:, -1] == 2
    rows = []
    for f in (-1, 0, 1, 2, 3):
        branch = int(f != 0)
        mask = d["fault"] == f if f > 0 else d["fault"] > 0
        other = twin["strict"][:, branch].any(1)
        ok = d["strict"][:, branch, -1]
        accept = used & mask
        eligible = mask & ~other
        rows.append(dict(n=int(mask.sum()), neither=int(eligible.sum()), detected=int((eligible & offered).sum()),
                         used=int(accept.sum()), unique=int((accept & ok & ~other).sum()),
                         lost=int((accept & ~ok & other).sum()), stuck=int((accept & ~ok & ~other).sum()),
                         ties=int((accept & ok & other).sum())))
    return dict(rows=rows, **{k: v.tolist() for k, v in twin.items()})


def report(seeds, run):
    parts = [run(seeds, i, s) for i, s in enumerate(seeds)]
    d = join([attach(data, source) for data, source, _ in parts])
    validate(d)
    if seeds in (OLD, previous.TEST, previous.CHECK):
        return group(4, d)
    world = torch.arange(len(d["truth"]))//N % 6
    first = d["starts"].view(-1, 6, N, 6, 2)
    assert torch.equal(first, first[:, :1].expand_as(first))
    groups = [group(w, {k: x[world == w] for k, x in d.items()}) for w in range(6)]
    pair = join([r for _, _, r in parts])
    check = counterfactual({k: x[world == 4] for k, x in d.items()}, pair)
    return dict(seeds=seeds, stats=groups[:5], twin=groups[5], comparison=check)


def package(device, run):
    old = json.loads(previous.REPORT.read_text("utf8"))
    legacy = report(OLD, run)
    assert legacy["rows"][0]["loss45"] == old["legacy"]["rows"][-1]["loss45"]
    prior = []
    for seeds, archived in ((previous.TEST, old), (previous.CHECK, old["confirm"])):
        g = report(seeds, run)
        saved = archived["stats"][4]["rows"][-1]
        for k in ("clean", "shock"):
            for metric in ("strict", "hits", "paused", "defer"):
                assert g["rows"][0][k][metric] == saved[k][metric]
        assert g["rows"][0]["byFault"][0]["strict"] == saved["byFault"][0]["strict"] == 37
        prior.append(g)
    return dict(policies=POLICIES, worlds=WORLDS, faults=FAULTS, device=device, n=N, margin=MARGIN,
                threshold=THRESHOLD, calibrationSeeds=CAL, oldSeeds=OLD, priorSeeds=(previous.TEST, previous.CHECK),
                legacy=legacy, prior=prior, **report(TEST, run), confirm=report(CHECK, run))


def evaluate():
    models, tools = teams(), resources()
    with closing(GPU()) as gpu:
        def run(seeds, i, s):
            old = seeds == OLD
            source = subset(collect(models[i], tools, s, gpu, old, True), seeds)
            data = collect51(models[i], tools, s, source, gpu, old)
            pair = twins(models[i], tools, s, source, data, gpu) if seeds in (TEST, CHECK) else None
            return data, source, pair

        return package(gpu.device, run)


def publish(data, demo=None):
    cases = [dict(name="限幅后另找路", seed=98, goal=[25, 12], world=4, fault=1),
             dict(name="微调救回", seed=71, goal=[9, 15], world=4, fault=1),
             dict(name="完全失效靠首推", seed=140, goal=[6, 19], world=4, fault=2),
             dict(name="改坏胜局", seed=26, goal=[9, 10], world=4, fault=1),
             dict(name="偏转后得分", seed=125, goal=[9, 13], world=4, fault=3),
             dict(name="坚持更好", seed=78, goal=[8, 14], world=4, fault=1)]
    if demo is None:
        demo = run_experiment(98, 4, [25, 12], 1)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
