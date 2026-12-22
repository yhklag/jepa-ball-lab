"""用付费的已知位置实验推断接线。跨轮只保留三种接线的概率。"""
import torch

from lesson3 import generator
from lesson28 import entropy
from lesson30 import auxiliary, fixture_rates, main_rates, states
from lesson30_world import FIXTURES, wiring_trials

CHECKS = (1, 8, 32, 64, 128)
BENCHES = 768
K = len(FIXTURES)


def information(p, mass):
    # p 是给定每种接线后各种动作的亮灯概率。
    p = p.clamp(0, 1)
    return entropy((mass * p).sum(-2).clamp(0, 1)) - (mass * entropy(p)).sum(-2)


def design(cal, device):
    prior = states(cal, device)
    fixtures = fixture_rates(cal, device)
    main = main_rates(fixtures)
    aux = torch.cat([auxiliary(fixtures, prior, g) for g in (1, 2, 3)], -1)
    # 主门单独读一位无法辨认接线。先比较“主测 + 一次副测”的预期信息。
    plans = []
    for likelihood in (main, 1 - main):
        weight = prior[:, None] * likelihood
        mass = weight.sum(0)
        prob = (weight.T @ aux[0, :, :K]) / mass[:, None]
        other = (weight.T @ aux[1, :, :K]) / mass[:, None]
        p = torch.stack([prob, other, other], 1)
        plans.append(information(p, p.new_full((K, 3, 1), 1/3)).amax(1) * mass)
    return prior, main, aux, torch.stack(plans).sum(0).argmax()


def follow(cal, n, rounds, seed, device, active, read):
    prior, main, aux, best = design(cal, device)
    joint = prior.new_full((n, 3), 1/3)
    rng = generator(seed + 30200000)
    random = torch.randint(K, (rounds, n, 3), generator=rng).to(device)
    order = torch.rand(rounds, n, 3, generator=rng).argsort(-1).to(device)
    gates = torch.arange(3, device=device).repeat_interleave(K)
    log = []
    for t in range(rounds):
        # 重新抽取的故障在本轮内持续，不能把同源读数当独立事件相乘。
        idx = best.expand(n) if active else random[t, :, 0]
        gate = torch.zeros_like(idx)
        bit = read(t, gate, idx)
        p = main.T[idx]
        weight = joint[:, :, None] * prior * torch.where(bit[:, None], p, 1-p)[:, None]
        history = [(gate, idx, bit)]
        for j in range(2):
            if active:
                weight = weight / weight.sum((1, 2), keepdim=True).clamp_min(1e-20)
                marginal = weight.sum(2, keepdim=True)
                # 批量算出每种接线下的预测，选择互信息最大的未用副门和夹具位置。
                expected = torch.bmm(weight.transpose(0, 1), aux).transpose(0, 1)
                score = information(expected / marginal.clamp_min(1e-20), marginal)
                score.masked_fill_(gates[None] + 1 == gate[:, None], -torch.inf)
                pick = score.argmax(1)
            else:
                pick = order[t, :, j] * K + random[t, :, j+1]
            gate, idx = gates[pick] + 1, pick % K
            bit = read(t, gate, idx)
            p = aux.permute(2, 0, 1)[pick]
            weight = weight * torch.where(bit[:, None, None], p, 1-p)
            history.append((gate, idx, bit))
        joint = weight.sum(2).clamp_min(1e-12)
        joint = joint / joint.sum(1, keepdim=True)
        log.append((joint, history))
    return log


def experiment(cal, seed, device, n=BENCHES, rounds=CHECKS[-1]):
    rows = torch.arange(n, device=device)
    truth, tape = wiring_trials(n, rounds, seed, device)

    def read(t, gate, idx):
        return tape[t, rows, gate, idx]

    active = follow(cal, n, rounds, seed, device, True, read)
    random = follow(cal, n, rounds, seed, device, False, read)
    negative, tape = wiring_trials(n, rounds, seed, device, unrelated=True)
    assert torch.equal(negative, truth)
    control = follow(cal, n, rounds, seed, device, True, read)
    return truth, active, random, control


def summarize(cal, seed, device):
    truth, active, random, control = experiment(cal, seed, device)

    def score(log):
        return [float((log[t-1][0].argmax(1) + 1 == truth).float().mean()) for t in CHECKS]

    trace = []
    for prob, history in active:
        gates, fixtures, hits = zip(*history)
        trace.append(dict(prob=prob[0].tolist(), gates=[int(g[0]) for g in gates],
                          fixtures=[int(f[0]) for f in fixtures], hits=[bool(h[0]) for h in hits]))
    return dict(n=BENCHES, seed=seed, rounds=CHECKS[-1], checks=CHECKS, partner=int(truth[0]),
                trace=trace, fixtureMap=FIXTURES, active=score(active), random=score(random),
                nullRate=score(control))
