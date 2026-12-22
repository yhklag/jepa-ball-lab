"""第二十一课 GPU 实验。基础预测器、探针、干预选位和最终考试分开。"""
import json

import torch
from torch.nn import functional as F

from experiment import RUNS, numbers
from lesson3 import generator
from lesson4 import frozen_encoder
from lesson20 import MemoryNet, camera, tokens
from lesson20_train import SEEDS, TRAIN, precise_gpu, train
from lesson20_world import scenes
from lesson21 import (DELAYS, K, MODES, NAMES, RANDOM_N, WEIGHTS, WIDTH, blank, case, decode,
                      frozen_gru, masks, reader, replay, schedule)
from lesson21_world import grid, openings, outcome

FAMILIAR = (1, 2, 3, 4, 5)
FIT, TEST = 192, 64
FIT_SEED, TEST_SEED = 3100011, 3200011


def varied_gru(encoder, device):
    xy, actions = scenes(TRAIN, 2000001, varied=True)
    z, pos = camera(encoder, xy.to(device))
    data = tokens(z, pos, actions.to(device)), z.diff(dim=1), pos.diff(dim=1)
    net, loss = train(2, SEEDS[0], data, device)
    return net.requires_grad_(False), loss


@torch.no_grad()
def memories(net, base, index):
    return torch.cat([net.body(schedule(base, ix))[1][0] for ix in index.split(2048, dim=1)])


def select(h):
    # 固定开场和另外两个因素，改变一个因素。按每个分量的组内均方变化排序。
    cube = h.view(-1, 8, 3, len(FAMILIAR), WIDTH)
    scores = torch.stack([cube.var(dim=axis, correction=0).reshape(-1, WIDTH).mean(0).sqrt()
                          for axis in (1, 2, 3)])
    return scores.topk(K, dim=1).indices, scores


def fit_reader(h, labels):
    torch.manual_seed(2101)
    probe = reader().to(h.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=.004)
    _, d, s, age = labels.to(h.device)
    batches = torch.randint(len(h), (1400, 512), generator=generator(2102)).to(h.device)
    for ix in batches:
        out = probe(h[ix])
        loss = (F.cross_entropy(out[:, :8], d[ix]) + F.cross_entropy(out[:, 8:11], s[ix])
                + F.mse_loss(out[:, 11], (age[ix] - 3) / 2))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return probe.eval().requires_grad_(False)


def metrics(probe, h, labels):
    d, s, a = decode(probe, h)
    _, direct, power, age = labels.to(h.device)
    return torch.stack([(d == direct).float().mean(-1), (s == power).float().mean(-1),
                        (a - age).abs().mean(-1), a.mean(-1)], -1)


def record(row):
    return dict(zip(("dir", "power", "age", "ageRead"), numbers(row.cpu()), strict=True))


@torch.no_grad()
def ablate(probe, mean, h, ix, top, mask):
    # 与提前三帧移植不同，这里在最终读出前遮掉相应分量，看读出器受多大影响。
    selected = torch.zeros(3, WIDTH, dtype=torch.bool, device=h.device).scatter_(1, top, True)
    edits = torch.cat([selected, mask[1:]])
    score = [metrics(probe, h, ix)]
    for block in edits.split(4):
        score.extend(metrics(probe, torch.where(block[:, None], mean, h), ix).unbind())
    return [record(v) for v in score[:4]] + [record(torch.stack(score[4:]).mean(0))]


@torch.no_grad()
def score(net, probe, opening, base, pos, mask, delay):
    ix = grid(len(base), [delay])
    # 同一开场、同一力度、同一等待时间，仅方向相反。
    partner = torch.arange(ix.size(1), device=base.device).view(-1, 8, 3).roll(4, 1).flatten()
    _, hidden, pred = case(net, base, pos, ix, partner, mask)
    answer = outcome(opening, ix).to(base.device)
    gap = (pred - pred[:, partner]).norm(dim=-1).mean(1)
    err = (pred - answer).norm(dim=-1).mean(1)
    donor = (pred - pred[0, partner]).norm(dim=-1).mean(1)
    rows = torch.stack([gap, err, donor], -1)
    # 每个随机条件先逐套打分再取均值，避免平均预测点抵消误差。
    original, erase, neutral, swap, full = rows.split([1, RANDOM_N + 1, 1, RANDOM_N + 1, 1])
    summary = torch.stack([original[0], erase[0], erase[1:].mean(0), neutral[0],
                           swap[0], swap[1:].mean(0), full[0]])
    stats = [dict(zip(("gap", "err", "donor"), row, strict=True)) for row in numbers(summary.cpu())]
    return dict(delay=delay, gap=float((answer - answer[partner]).norm(dim=-1).mean()),
                maxSwapError=float((pred[-1] - pred[0, partner]).norm(dim=-1).max()),
                stats=stats, **record(metrics(probe, hidden[0], ix)))


def experiment(device):
    encoder = frozen_encoder()[0].to(device)
    varied, losses = varied_gru(encoder, device)
    train_base, _ = blank(encoder, openings(FIT, FIT_SEED), device)
    train_ix = grid(FIT, FAMILIAR)
    test_opening = openings(TEST, TEST_SEED)
    base, pos = blank(encoder, test_opening, device)
    test_ix = grid(TEST, FAMILIAR)
    # 保留相同数量的读出器训练样本。长范围对照会看到更长的标签，不计入外推成绩。
    long_ix = grid(FIT * len(FAMILIAR) // 12, tuple(range(1, 13)))
    torch.manual_seed(SEEDS[0])
    initial = MemoryNet(2).to(device).eval().requires_grad_(False)
    control = fit_reader(memories(initial, train_base, train_ix), train_ix)
    untrained = record(metrics(control, memories(initial, base, test_ix), test_ix))
    # 方向能从随机网络解码出来时，检查其原生预测头实际上把两球分开了多远。
    ix = grid(TEST, [5])
    x = schedule(base, ix)
    pred = initial(x)[1][:, -1].view(TEST, 8, 3, 2)
    untrained["gap5"] = float((pred - pred.roll(4, 1)).norm(dim=-1).mean())
    groups, probes = [], []
    for net in (frozen_gru().to(device), varied):
        fit_h = memories(net, train_base, train_ix)
        top, sensitivity = select(fit_h)
        mask = masks(top, device)
        probe = fit_reader(fit_h, train_ix)
        h = memories(net, base, test_ix)
        results = ablate(probe, fit_h.mean(0), h, test_ix, top, mask)
        scores = [score(net, probe, test_opening, base, pos, mask, d) for d in DELAYS]
        long_probe = fit_reader(memories(net, train_base, long_ix), long_ix)
        for row in scores:
            ix = grid(TEST, [row["delay"]])
            row["longRead"] = record(metrics(long_probe, memories(net, base, ix), ix))
        groups.append(dict(top=top.tolist(), sensitivity=numbers(sensitivity.cpu()),
                           ablate=results, scores=scores))
        probes.append(probe.cpu().state_dict())
        print(NAMES[len(groups) - 1], results[0], flush=True)
    report = dict(models=NAMES, modes=MODES, groups=groups, n=TEST * 24, randomN=RANDOM_N,
                  device=torch.cuda.get_device_name(), fitN=train_ix.size(1), testN=test_ix.size(1),
                  trainSeed=SEEDS[0], loss100=losses, untrained=untrained)
    weights = dict(varied=varied.cpu().state_dict(), probes=probes)
    result = replay(2, report, weights)
    torch.save(weights, WEIGHTS)
    (RUNS / "lesson21.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    with precise_gpu():
        experiment("cuda")
