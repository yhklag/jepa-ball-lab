"""第二十四课。分支轨迹监督、概率评分和配对主动探索。"""
import json
import math

import torch
from torch.nn import functional as F

from lesson3 import generator
from lesson20_train import precise_gpu
from lesson23_world import ACTIONS, ENVS, openings
from lesson24 import (BUDGET, LAGS, METHODS, RUNS, THRESHOLD, WEIGHTS, entropy, explore,
                      frozen_encoder, frozen_gru, inputs, predictor, replay, uncertainty)
from lesson24_world import draw, futures, trials

FIT, TEST = 1536, 1024
FIT_SEED, TEST_SEED = 241001, 244001
SEEDS = (2401, 2411, 2421)


def dataset(encoder, net, n, seed, device):
    world = openings(n, seed)
    x, start = inputs(encoder, net, world[0].to(device))
    target = futures(world).to(device)
    return x, start, target


def frequencies(seed):
    # 训练阶段按环境独立采样。测试只带走频率表，不给出当前环境或下一次延迟。
    env = torch.arange(len(ENVS)).repeat_interleave(FIT)
    sampled = draw(env, len(ACTIONS), generator(seed + 240000))
    return F.one_hot(sampled, len(LAGS)).float().view(3, -1, 3).mean(1)


def fit(data, seed):
    features, start, target = data
    x = features.flatten(0, 1)
    y = (target - start[:, None, None, None]).flatten(0, 1)
    torch.manual_seed(seed)
    model = predictor().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
    steps = 3200
    batches = torch.randint(len(x), (steps, 512), generator=generator(seed + 1)).to(x.device)
    for t, idx in enumerate(batches):
        loss = F.mse_loss(model(x[idx]), y[idx])
        opt.param_groups[0]["lr"] = .003 * (.52 + .48 * math.cos(math.pi * t / steps))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("轨迹训练出现非有限值")
    return model.eval().requires_grad_(False), frequencies(seed).to(x.device)


def performance(count, decision, env):
    correct = decision == env
    wrong = (decision >= 0) & ~correct
    return dict(count=count.float().mean().item(), correct=correct.float().mean().item(),
                wrong=wrong.float().mean().item(), open=(decision < 0).float().mean().item(),
                curve=[(correct & (count <= t)).float().mean().item() for t in range(1, BUDGET + 1)])


def stopping(history, env, threshold):
    # 停止门槛不会改变停前的策略。用同一完整试推序列求首次过线，避免换考卷。
    confidence, guess = history[1:].max(-1)
    reached = confidence >= threshold
    first = reached.long().argmax(0)
    done = reached.any(0)
    count = torch.where(done, first + 1, BUDGET)
    decision = torch.where(done, guess.gather(0, first[None])[0], -1)
    return dict(threshold=threshold, **performance(count, decision, env))


def energy(paths, truth, prob, actual):
    """每条六帧轨迹展平，使用均方根空间距离。对所有可能的真实分支精确求期望。"""
    x, y = paths.flatten(-2), truth.flatten(-2)
    scale = math.sqrt(paths.size(-2))
    separation = torch.cdist(x, x) / scale
    distance = torch.cdist(x, y) / scale
    expected = (distance * actual[:, None, None, :]).sum(-1)
    mean_path = (x * prob[:, None, :, None]).sum(-2, keepdim=True)
    single = ((mean_path - y).norm(dim=-1) * actual[:, None]).sum(-1) / scale
    favorite = expected[torch.arange(len(x), device=x.device), :, prob.argmax(-1)]
    reward = (separation * prob[:, None, None, :]).sum(-1)
    multi = ((expected - .5 * reward) * prob[:, None]).sum(-1)
    return favorite, single, multi


def forecast(paths, truth, belief, rates, env, step):
    # 新的一次推力独立抽签。考察全部24种动作，避免不同策略选题难度不同。
    prob = belief @ rates
    actual = paths.new_tensor([[1., 0., 0.], [0., 0., 1.], [0., .5, .5]])[env]
    best, single, multi = energy(paths, truth, prob, actual)
    parts = uncertainty(belief, rates)
    excess = (prob - actual).square().sum(-1)
    brier = excess + 1 - actual.square().sum(-1)
    confidence, pred = prob.max(-1)
    freq = actual.gather(1, pred[:, None]).squeeze(1)
    bucket = (confidence * 10).long().clamp_max(9)
    # 同置信度区间内「最高概率」与独立新抽签的实际期望命中率之差。
    ece = sum(((confidence - freq) * (bucket == b)).mean().abs() for b in range(10))
    values = dict(map=best.mean(1), mean=single.mean(1), multi=multi.mean(1), brier=brier,
                  excess=excess, know=parts[:, 0], noise=parts[:, 1], confidence=confidence,
                  hit=freq, entropy=entropy(belief))
    def summary(mask):
        return {name: item[mask].mean().item() for name, item in values.items()}

    return dict(summary(slice(None)), round=step, ece=ece.item(),
                byEnv=[summary(env == k) for k in range(3)])


@torch.no_grad()
def exam(model, rates, data, draws):
    x, start, truth = data
    paths = model(x) + start[:, None, None, None]
    env = draws[0]
    scores = []
    for method in range(len(METHODS)):
        count, decision, _, _ = explore(paths, start, rates, truth, draws, method)
        row = performance(count, decision, env)
        row["byEnv"] = [performance(count[env == i], decision[env == i], env[env == i])
                        for i in range(3)]
        scores.append(row)
    # 另一批计算强制继续收集证据，避免后几轮只剩最困难的未决样本。
    _, _, history, _ = explore(paths, start, rates, truth, draws, 3, stop=False)
    predictions = [forecast(paths.repeat(3, 1, 1, 1, 1), truth.repeat(3, 1, 1, 1, 1),
                            history[t], rates, env, t) for t in (0, 1, 3, 5, 8)]
    thresholds = [stopping(history, env, p) for p in (.90, .95, .98, .99)]
    return dict(scores=scores, forecast=predictions, thresholds=thresholds, rates=rates.tolist(),
                branchError=(paths - truth).norm(dim=-1).mean((0, 1, 3)).tolist())


def average(results):
    first = results[0]
    if isinstance(first, dict):
        return {key: average([r[key] for r in results]) for key in first}
    if isinstance(first, list):
        return [average(group) for group in zip(*results, strict=True)]
    return first if isinstance(first, int) else sum(results) / len(results)


def experiment():
    encoder, net = frozen_encoder()[0].cuda(), frozen_gru().cuda()
    train = dataset(encoder, net, FIT, FIT_SEED, "cuda")
    test = dataset(encoder, net, TEST, TEST_SEED, "cuda")
    draws = trials(TEST, TEST_SEED, "cuda")
    results = []
    for seed in SEEDS:
        model, rates = fit(train, seed)
        report = exam(model, rates, test, draws)
        results.append(report)
        print(seed, "信息增益", report["scores"][3]["count"], report["scores"][3]["correct"], flush=True)
        if seed == SEEDS[0]:
            weights = dict(model=model.cpu().state_dict(), rates=rates.cpu())
    report = dict(average(results), runs=results, seeds=SEEDS, fit=FIT, n=TEST, testSeed=TEST_SEED,
                  device=torch.cuda.get_device_name(), envs=ENVS, lags=LAGS, methods=METHODS,
                  budget=BUDGET, threshold=THRESHOLD)
    demo = replay(7, report, weights)
    text = json.dumps(demo, ensure_ascii=False, allow_nan=False)
    torch.save(weights, WEIGHTS)
    (RUNS / "lesson24.json").write_text(text, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        experiment()
