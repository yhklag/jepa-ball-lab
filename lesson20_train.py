"""第二十课的配对训练与封闭考试。默认要求 CUDA，训练结束才生成未见题。"""
import json
import math
from contextlib import contextmanager
from time import perf_counter

import torch
from torch.nn import functional as F

from experiment import RUNS, numbers
from lesson3 import generator
from lesson4 import frozen_encoder
from lesson20 import NAMES, WEIGHTS, WINDOW, MemoryNet, camera, replay, tokens
from lesson20_world import GROUPS, STEPS, scenes

SEEDS = (2001, 2002, 2003)
TRAIN, BATCH, UPDATES = 24576, 192, 2400
N = 512
START = STEPS // 2


@contextmanager
def precise_gpu():
    """统一训练与考试的计算路径，便于与 CPU 回放逐点核对。"""
    tf32, fast = torch.backends.cudnn.allow_tf32, torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.mha.set_fastpath_enabled(False)
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.mha.set_fastpath_enabled(fast)


def dataset(encoder, device):
    xy, actions = scenes(TRAIN, 2000001)
    z, pos = camera(encoder, xy.to(device))
    return tokens(z, pos, actions.to(device)), z.diff(dim=1), pos.diff(dim=1)


def train(index, seed, data, device):
    torch.manual_seed(seed)
    model = MemoryNet(index).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, fused=True)
    inputs, latent, move = data
    # 同一训练种子的四组使用完全相同的批次和顺序。
    batches = torch.randint(len(inputs), (UPDATES, BATCH), generator=generator(seed + 100)).to(device)
    losses = []
    for step, ix in enumerate(batches):
        warm = min(1., (step + 1) / 80)
        optimizer.param_groups[0]["lr"] = .002 * warm * (.55 + .45 * math.cos(math.pi * step / UPDATES))
        dz, delta = model(inputs[ix])
        loss = 10 * F.mse_loss(dz, latent[ix]) + F.mse_loss(delta, move[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        losses.append(loss.detach())
    return model.eval(), numbers(torch.stack(losses).view(-1, 100).mean(1).cpu())


def fit(device):
    encoder = frozen_encoder()[0].to(device)
    data = dataset(encoder, device)
    nets, logs = [], []
    for seed in SEEDS:
        group = []
        for i, name in enumerate(NAMES):
            start = perf_counter()
            net, losses = train(i, seed, data, device)
            elapsed = round(perf_counter() - start, 3)
            group.append(net)
            logs.append(dict(seed=seed, name=name, seconds=elapsed, loss100=losses))
            print(seed, name, elapsed, losses[0], losses[-1], flush=True)
        nets.append(group)
    return nets, logs


def shuffled_prefix(x, t, rng):
    """单独重放截至 t 的前缀。只重排最近四条之前的指令，保留图像、次数和大小。"""
    prefix = x[:, :t + 1].clone()
    cut = t + 1 - WINDOW
    if cut > 1:
        order = torch.rand(len(x), cut, generator=rng).argsort(1).to(x.device)
        prefix[:, :cut, -2:] = x[:, :cut, -2:].gather(1, order[..., None].expand(-1, -1, 2))
    return prefix


def mean(values):
    return numbers(values.mean(0).cpu())


@torch.no_grad()
def exam(nets, logs, device):
    encoder = frozen_encoder()[0].to(device)
    rows, pairs = [], []
    models = [net for group in nets for net in group]
    for k, (key, label) in enumerate(GROUPS.items()):
        xy, actions = scenes(N, 2100001 + k, key)
        z, pos = camera(encoder, xy.to(device))
        x = tokens(z, pos, actions.to(device))
        answer = xy[:, START + 1:].to(device)
        pred = [pos[:, START:-1] + net(x)[1][:, START:] for net in models]
        errors = (torch.stack(pred) - answer).norm(dim=-1).mean((1, 2)).view(len(nets), -1)
        changed = []
        rng = generator(2200001 + k)
        for t in range(START, STEPS):
            prefix = shuffled_prefix(x, t, rng)
            altered = torch.stack([net(prefix)[1][:, -1] for net in models]) + pos[:, t]
            changed.append((altered - answer[:, t - START]).norm(dim=-1).mean(1))
        shuffled = torch.stack(changed).mean(0).view_as(errors)
        rows.append(dict(label=label, id=key, error=mean(errors), sd=numbers(errors.std(0, correction=0).cpu()),
                         shuffled=mean(shuffled), bySeed=numbers(errors.cpu())))
        if key == "lock":
            # 单独计分第一次解锁（含前半段）。只在评分时从真实静止区间定位。
            still = (xy[:, 1:] == xy[:, :-1]).all(-1)
            release = (still[:, :-1] & ~still[:, 1:]).long().argmax(1).to(device) + 1
            i = torch.arange(N, device=device)
            result = torch.stack([net(x)[1][i, release] for net in models]) + pos[i, release]
            err = (result - xy.to(device)[i, release + 1]).norm(dim=-1).mean(1)
            rows[-1]["release"] = mean(err.view(len(nets), -1))
    for lag in (5, 8):
        xy, actions = scenes(N, 2300001, pair_delay=lag)
        z, pos = camera(encoder, xy[:, :-1].to(device))
        x = tokens(z, pos, actions.to(device))
        forecast = torch.stack([pos + net(x)[1] for net in models])
        pred = forecast[:, :, -1]
        answer = xy[:, -1].to(device)
        actual_gap = (answer[:N] - answer[N:]).norm(dim=-1).mean()
        # 从发令时就逐步量一次分叉，检查模型会不会在真正生效前抢跑。
        gap = (forecast[:, :N] - forecast[:, N:]).norm(dim=-1).mean(1)
        curve = gap.view(len(nets), len(NAMES), STEPS)[:, :, -lag - 1:]
        errors = (pred - answer).norm(dim=-1).mean(1)
        pairs.append(dict(delay=lag, gap=float(actual_gap), error=mean(errors.view(len(nets), -1)),
                          predGap=mean(curve[:, :, -1]), gapCurve=mean(curve)))
    params = [sum(p.numel() for p in net.parameters()) for net in nets[0]]
    return dict(device=torch.cuda.get_device_name(), seeds=SEEDS, n=N, steps=UPDATES, trainN=TRAIN,
                params=params, rows=rows, pairs=pairs, training=logs, torchVersion=str(torch.__version__))


def publish(nets, logs, device):
    report = exam(nets, logs, device)
    # 预先选定第一轮用于网页重放，不按考试成绩选权重。
    states = [net.cpu().state_dict() for net in nets[0]]
    result = replay(2, report, states)
    torch.save(states, WEIGHTS)
    (RUNS / "lesson20.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for row in report["rows"]:
        print(row["label"], row["error"], row["shuffled"])
    print(report["pairs"])


if __name__ == "__main__":
    torch.set_num_threads(3)
    with precise_gpu():
        publish(*fit("cuda"), "cuda")
