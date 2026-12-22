"""第三十六课。相同起点、批次和标签的二乘二实验，训练结束才开启盲测。"""
import json
import math

import torch
from torch.nn import functional as F

from lesson3 import generator
from lesson4 import frozen_encoder
from lesson5 import history
from lesson20_train import precise_gpu
from lesson36 import Controller, METHODS, REPORT, WEIGHTS, interactive, load_team, play, run_experiment
from lesson36_world import INTERVAL, LIMIT, TARGET_RADIUS, WORLDS, limit, scene
from physics import SIZE, render, rollout

SEEDS = (3601, 3602, 3603)
TRAIN, BATCH, UPDATES = 49152, 256, 1800
N = 1024


@torch.no_grad()
def dataset(encoder, device):
    # 专家只教无阻力场地的直线瞄准。预测训练另抽随机推力，防止把目标当未来。
    u = torch.rand(TRAIN, 8, generator=generator(3600001))
    p = 6+20*u[:, :2]
    v = 2.4*(u[:, 2:4]-.5)
    goal = 7+18*u[:, 4:6]
    probe = limit(2.8*(u[:, 6:8]-.5))
    expert = limit((goal-p)/14-v)
    future = rollout(p, v+probe, INTERVAL+1)[:, -1]
    frames = torch.cat([history(p, v), goal[:, None], future[:, None]], 1)
    z = torch.cat([encoder.encode(render(block.to(device))) for block in frames.split(512)])
    return z[:, :-2], z[:, -2], expert.to(device), probe.to(device), z[:, -1]


def train(index, seed, data, device):
    torch.manual_seed(seed)
    model = Controller(index >= 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    ids = torch.randint(TRAIN, (UPDATES, BATCH), generator=generator(100+seed)).to(device)
    trace = []
    for step, batch in enumerate(ids):
        past, target, expert, probe, future = [x[batch] for x in data]
        h = model.observe(past)
        action = model.act(h, past[:, -1], target)
        imitate = F.mse_loss(action, expert)
        prediction = F.mse_loss(model.future(h, probe), future)
        # 四组都做前向与反向计算，仅两组允许未来误差改变共享状态编码。
        loss = imitate + (.10 if index % 2 else 0.)*prediction
        opt.param_groups[0]["lr"] = .002*(.55+.45*math.cos(math.pi*step/UPDATES))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1) in (1, 300, 900, UPDATES):
            trace.append(dict(step=step+1, imitation=float(imitate.detach()), future=float(prediction.detach())))
    assert all(math.isfinite(x[k]) for x in trace for k in ("imitation", "future"))
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, trace


def train_all(encoder, device):
    data = dataset(encoder, device)
    weights, traces = [], []
    for seed in SEEDS:
        group, curves = [], []
        for i in range(4):
            state, curve = train(i, seed, data, device)
            print(seed, METHODS[i], curve[-1], flush=True)
            group.append(state)
            curves.append(curve)
        weights.append(group)
        traces.append(curves)
    return weights, traces


@torch.no_grad()
def examine(encoder, states, seed, device):
    # 同一训练种子的所有方法共用考题，绝不按考分选权重。
    team = load_team(states, device)
    rows = [dict(hits=[], first=[], pushes=[]) for _ in team]
    paired = []
    for world in range(5):
        p, v, goal = (x.to(device) for x in scene(N, seed, world))
        results = []
        for net, row in zip(team, rows):
            r = play(encoder, net, (p, v), goal, world)
            assert r["actions"].norm(dim=-1).max() <= LIMIT+1e-5
            results.append(r["hit"])
            row["hits"].append(int(r["hit"].sum()))
            row["first"].append(int((r["frames"] <= INTERVAL).sum()))
            row["pushes"].append(int(((r["frames"]-1)//INTERVAL+1).sum()))
            if world == 4:
                # 同一开场、同一目标，只撤掉挡板。此组布局与熟悉场地不同，需单独复核。
                clear = play(encoder, net, (p, v), goal, 0)
                assert torch.equal(r["actions"][:, 0], clear["actions"][:, 0])
                row["wallOff"] = int(clear["hit"].sum())
        paired.append([dict(saved=int((results[3] & ~ref).sum()),
                            lost=int((~results[3] & ref).sum())) for ref in results])
    # 同一开场分别给左右目标；负对照中给错目标图，裁判仍按原题打分。
    p, v, right = (x.to(device) for x in scene(N, seed, 5))
    left = right.clone()
    left[:, 0] = SIZE-right[:, 0]
    goals = torch.cat([left, right])
    pair = (p.repeat(2, 1), v.repeat(2, 1))
    for net, row in zip(team, rows):
        r = play(encoder, net, pair, goals, 5)
        a, b = r["hit"].chunk(2)
        l, h = r["actions"][:, 0, 0].chunk(2)
        wrong = play(encoder, net, pair, goals, 5, shown=goals.roll(N, 0))
        row.update(left=int(a.sum()), right=int(b.sum()), both=int((a & b).sum()),
                   reverse=int(((h > 0) & (l < 0)).sum()),
                   respond=int((h-l > .10).sum()), wrong=int(wrong["hit"].sum()))
    # 独立核验预测头是否使用动作。这里没有目标图，打乱的是送给预测器的推力。
    p, v, _ = (x.to(device) for x in scene(N, seed+10000, 0))
    push = limit(2.8*(torch.rand(N, 2, generator=generator(seed+60000)).to(device)-.5))
    past = encoder.encode(render(history(p, v)))
    actual = encoder.encode(render(rollout(p, v+push, INTERVAL+1)[:, -1]))
    probes = []
    for net in (team[1], team[3]):
        h = net.observe(past)
        probes.append(dict(correct=float(F.mse_loss(net.future(h, push), actual)),
                           shuffled=float(F.mse_loss(net.future(h, push.roll(1, 0)), actual))))
    return dict(seed=seed, rows=rows, probes=probes, paired=paired)


def summarize(runs, device):
    n = N*len(runs)
    rows = []
    for records in zip(*(r["rows"] for r in runs), strict=True):
        def counts(name):
            return [sum(values) for values in zip(*(row[name] for row in records), strict=True)]
        hits, first, pushes = map(counts, ("hits", "first", "pushes"))
        pairs = {k: sum(row[k] for row in records)/(n*(2 if k == "wrong" else 1))
                 for k in ("left", "right", "both", "respond", "wrong")}
        rows.append(dict(rates=[x/n for x in hits], ood=sum(hits[1:])/(4*n),
                         early=sum(first[1:])/(4*n), pushes=sum(pushes[1:])/(4*n), **pairs))
    effects = []
    for name, high, low in (("相对变化减绝对目标", (2, 3), (0, 1)),
                            ("加预测减不加预测", (1, 3), (0, 2))):
        deltas = []
        for run in runs:
            hits = [sum(row["hits"][1:]) for row in run["rows"]]
            deltas.append((sum(hits[i] for i in high)-sum(hits[i] for i in low))/(8*N))
        effects.append(dict(name=name, bySeed=deltas, delta=sum(deltas)/len(deltas)))
    return dict(n=n, seeds=SEEDS, device=device, rows=rows, effects=effects)


def evaluate_all(encoder, weights, traces):
    runs = [examine(encoder, group, seed+36000, "cuda") for seed, group in zip(SEEDS, weights, strict=True)]
    stats = summarize(runs, torch.cuda.get_device_name())
    torch.save(weights, WEIGHTS)
    interactive.cache_clear()
    demo = run_experiment(7, 0, [24, 9])
    report = dict(methods=METHODS, worlds=WORLDS, radius=TARGET_RADIUS, stats=stats,
                  runs=runs, training=dict(samples=TRAIN, batch=BATCH, updates=UPDATES, curves=traces), **demo)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")
    for method, row in zip(METHODS, stats["rows"]):
        print(method, row)
    print(stats["effects"])


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        visual = frozen_encoder()[0].to("cuda")
        evaluate_all(visual, *train_all(visual, "cuda"))
