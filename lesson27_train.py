"""第二十七课。保留 JEPA 动力学，在独立的模拟故障样本上训练诊断器、校准与盲测。"""
import json
import math
from itertools import permutations

import torch
import torch.nn.functional as F

from lesson3 import generator
from lesson20_train import precise_gpu
from lesson27 import (FULL, METHODS, RUNS, THRESHOLD, WEIGHTS, costs, follow, instruments,
                      observations, policy, reader)
from lesson27_world import COSTS, LABELS, PROBES, SOURCES, scenes

SEEDS = (2701, 2711, 2721)
FIT, CAL, TEST = 8192, 2048, 512
FIT_SEED, CAL_SEED, TEST_SEED = 271001, 272001, 274001


def train_reader(x, truth, seed):
    torch.manual_seed(seed)
    net = reader(x.size(-1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
    rng = generator(seed + 1)
    order = torch.randint(len(x) * 16, (3200, 512), generator=rng).to(x.device)
    for i, indices in enumerate(order):
        row = indices // 16
        logits = net(x[row, indices % 16])
        loss = F.cross_entropy(logits.flatten(0, 1), truth[row].flatten())
        opt.param_groups[0]["lr"] = .003 * (.52 + .48 * math.cos(math.pi * i / len(order)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("诊断器训练失败")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def calibrate(net, x, truth):
    # 用校准集前半选择温度，后半训练代价表，测试时保持不变。
    split = len(x) // 2
    scores = net(x)
    temps = x.new_tensor([.8, .9, 1., 1.1, 1.2, 1.35, 1.5, 1.75, 2.])
    y = truth[:split, None, 0].expand(-1, 16).flatten()
    loss = torch.stack([F.cross_entropy(scores[:split, :, 0].flatten(0, 1) / t, y) for t in temps])
    temp = temps[loss.argmin()]
    rule = policy((scores[split:, :, 0] / temp).softmax(-1))
    return float(temp), rule


def avg(x):
    return round(float(x.float().mean()), 7)


def best_fixed(probs):
    """只在校准集比较 24 种顺序，每个顺序也在首次达标时停。"""
    paths = []
    for order in permutations(range(4)):
        masks = [0]
        for j in order:
            masks.append(masks[-1] | (1 << j))
        paths.append(masks)
    paths = torch.tensor(paths, device=probs.device)
    paid = costs(probs.device)[paths]
    enough = probs.amax(-1)[:, paths] >= THRESHOLD
    fees = torch.where(enough, paid, sum(COSTS)).amin(2)
    chosen = paths[fees.float().mean(0).argmin()].tolist()
    return [(b ^ a).bit_length() - 1 for a, b in zip(chosen, chosen[1:])]


def twins_scores(probs, blind, labels):
    # 二选一强制答题时只在 JEPA 偏移与 JEPA 正常间比较。盲区另测能否暂缓。
    def binary(mask):
        return avg(probs[:, mask, 0, :2].argmax(-1) == labels[:, 0])

    return dict(single=binary(0), marker=binary(1), motion=binary(2), camera=binary(4),
                abstain=avg(blind[:, FULL, 0].amax(-1) < THRESHOLD))


def reliability(probs, batch):
    labels = batch["truth"]
    right = probs[:, FULL].argmax(-1) == labels
    joint = (labels[:, 0] != 0) & (labels[:, 1:] != 0).any(1)
    # 位移不能当作绝对位置。三路位置按正常概率加权，运动计只作为诊断证据。
    available = batch["alive"][:, :3].float()
    valid = available.any(1)
    def error(weight):
        w = available * weight
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        estimate = (batch["paths"][:, :3] * w[:, :, None, None]).sum(1)
        return avg((estimate - batch["actual"][:, 0]).norm(dim=-1)[valid])

    return dict(accuracy=avg(right.all(1)), perSource=[avg(v) for v in right.T],
                joint=int(joint.sum()), jointAccuracy=avg(right.all(1)[joint]),
                jointPerSource=[avg(v) for v in right[joint].T], positions=int(valid.sum()),
                uniform=error(1.), weighted=error(.02 + probs[:, FULL, :3, 0]))


def test_policy(probs, labels, rule, order):
    cost = costs(probs.device)
    trials = []
    for method in range(len(METHODS)):
        masks, answers = follow(probs, method, rule, order)
        paid = cost[masks[:, -1]]
        tests = (masks[:, 1:] != masks[:, :-1]).float().sum(1)
        trials.append(torch.stack([answers == labels[:, 0], (answers >= 0) & (answers != labels[:, 0]),
                                   answers < 0, paid, tests], 1))
    # 离线枚举。若所有子集均未达标，按协议要买齐再暂缓。
    enough = probs[:, :, 0].amax(-1) >= THRESHOLD
    floor = torch.where(enough, cost, sum(COSTS)).amin(1)
    return torch.stack(trials), floor


def summarize(trials, floor):
    rows = []
    for t in trials:
        good, bad, wait, paid, count = t.T
        rows.append(dict(cost=avg(paid), correct=avg(good), wrong=avg(bad), abstain=avg(wait),
                         answered=avg(good[wait == 0]), tests=avg(count)))
    return dict(methods=METHODS, scores=rows, floor=avg(floor))


def blind_copy(batch):
    # 固定标记和 B 均不可用，其他读数原样保留。失败的实验依旧收费。
    data = dict(batch)
    for key in ("alive", "paths"):
        data[key] = batch[key].clone()
        data[key][:, 2] = 0
    data["ok"] = torch.zeros_like(batch["ok"])
    return data


def exams(base):
    batch = scenes(*base, TEST, TEST_SEED, "cuda")
    twin = scenes(*base, TEST, TEST_SEED + 1, "cuda", twins=True)
    blind = observations(blind_copy(twin))
    assert torch.equal(blind[::2], blind[1::2])
    order = torch.rand(TEST, 4, generator=generator(TEST_SEED + 2)).argsort(1).cuda()
    return batch, observations(batch), twin["truth"], observations(twin), blind, order


@torch.no_grad()
def evaluate(net, temp, rule, exam):
    batch, x, truth, paired, blind, order = exam
    p = (net(x) / temp).softmax(-1)
    pairs = (net(paired) / temp).softmax(-1)
    hidden = (net(blind) / temp).softmax(-1)
    twins = twins_scores(pairs, hidden, truth)
    trials, floor = test_policy(p, batch["truth"], rule, order)
    report = dict(twins=twins, reliability=reliability(p, batch), policy=summarize(trials, floor))
    return report, trials.cpu(), floor.cpu()


def train():
    from lesson27 import replay
    base = instruments("cuda")
    fit = scenes(*base, FIT, FIT_SEED, "cuda")
    cal = scenes(*base, CAL, CAL_SEED, "cuda")
    x, z = observations(fit), observations(cal)
    exam = exams(base)
    results, trials, floors, best = [], [], [], []
    for seed in SEEDS:
        net = train_reader(x, fit["truth"], seed)
        temp, rule = calibrate(net, z, cal["truth"])
        row, logs, floor = evaluate(net, temp, rule, exam)
        order = best_fixed((net(z[CAL // 2:])[:, :, 0] / temp).softmax(-1))
        ranks = torch.tensor(order, device=x.device).argsort().expand(TEST, -1)
        # 与随机顺序共用同一套停止逻辑，此处提供校准集选出的固定排名。
        p = (net(exam[1]) / temp).softmax(-1)
        fixed = test_policy(p, exam[0]["truth"], rule, ranks)[0][3]
        best.append(fixed.cpu())
        results.append(dict(row, seed=seed, temperature=temp, fixedOrder=order))
        trials.append(logs)
        floors.append(floor)
        if seed == SEEDS[0]:
            saved = dict(net=net.cpu().state_dict(), temp=temp, rule=rule.cpu(), width=x.size(-1))
        print(seed, temp, row["twins"], row["reliability"]["jointAccuracy"],
              row["policy"]["scores"][4], flush=True)

    def pool(section):
        fields = {}
        for k in results[0][section]:
            values = torch.tensor([r[section][k] for r in results])
            if values.ndim == 2:
                fields[k] = [avg(v) for v in values.T]
            elif k in ("joint", "positions"):
                fields[k] = int(values[0])
            else:
                fields[k] = avg(values)
        return fields

    policies = summarize(torch.cat(trials, 1), torch.cat(floors))
    policies["bestFixed"] = summarize(torch.cat(best)[None], torch.cat(floors))["scores"][0]
    faults = exam[0]["truth"].cpu() != 0
    joint = (faults[:, 0] & faults[:, 1:].any(1)).repeat(len(SEEDS))
    policies["jointScores"] = summarize(torch.cat(trials, 1)[:, joint],
                                        torch.cat(floors)[joint])["scores"]
    # 三个模型重复测同一批开场，按开场配对后估计误差。
    delta = torch.stack([t[4] - t[2] for t in trials]).mean(0)
    policies["paired"] = dict(costSE=float(delta[:, 3].std() / TEST ** .5),
                              correctSE=float(delta[:, 0].std() / TEST ** .5))
    extra = torch.stack([t[4] - f for t, f in zip(trials, best)]).mean(0)
    policies["paired"]["vsBestCostSE"] = float(extra[:, 3].std() / TEST ** .5)
    policies["paired"]["vsBestCorrectSE"] = float(extra[:, 0].std() / TEST ** .5)
    report = dict(device=torch.cuda.get_device_name(), seeds=SEEDS, n=TEST, fit=FIT, cal=CAL,
                  testSeed=TEST_SEED, sources=SOURCES, labels=LABELS, probes=PROBES, costs=COSTS,
                  threshold=THRESHOLD, twins=pool("twins"), reliability=pool("reliability"),
                  policy=policies, runs=results)
    demo = replay(7, report, saved)
    blob = json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    torch.save(saved, WEIGHTS)
    (RUNS / "lesson27.json").write_text(blob, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        train()
