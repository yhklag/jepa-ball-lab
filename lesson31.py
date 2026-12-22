"""第三十一课。跨局只保存仪器后验和已节省的读数，不保存球路答案。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28 import PRICE, entropy
from lesson28_world import DESIGNS, FRAMES, SITES
from lesson31_world import DIRECTIONS, MAX_READS, PRIOR, prepare

METHODS = ("每局重置", "长期记忆", "余额作废", "跨局调配", "不限结余")
REPORT = RUNS / "lesson31.json"
ALLOWANCE = 3


def marginal(weights):
    joint = weights.unflatten(1, (2, 3))
    return torch.cat([joint[:, 1].sum(1, keepdim=True), joint.sum(1)], 1)


def follow(table, first, method, read):
    """read 仅向存活行返回本次所选实验的一个比特。余额单位为读数。"""
    rounds, n = first.shape
    prior = table.new_tensor(PRIOR).expand(n, -1)
    memory = prior
    bank = first.new_zeros(n)
    transfer = method in (3, 4)
    log = []
    for t in range(rounds):
        weights = .5 * (prior if method == 0 else memory).repeat(1, 2)
        prob = table[t]
        noise = entropy(prob)
        used = first.new_zeros((n, prob.size(2)))
        count = first.new_zeros(n)
        forced = first.new_zeros(n)
        live = torch.ones_like(count, dtype=torch.bool)
        settling = torch.zeros_like(live)
        steps = []
        # 本局只用当前拨款与过去结余。余下每局最多消化两次额外读数。
        cap = (bank + ALLOWANCE).clamp_max(MAX_READS)
        minimum = bank + ALLOWANCE - (rounds - t - 1) * (MAX_READS - ALLOWANCE)
        for k in range(MAX_READS if transfer else ALLOWANCE):
            pre = marginal(weights)
            if k == 0:
                pick = first[t]
            else:
                # I((球路,设备); 下一比特)。每个方向只追一次，校准可以重做。
                info = entropy((weights[:, :, None] * prob).sum(1).clamp(0, 1))
                info -= (weights[:, :, None] * noise).sum(1)
                info[:, :DIRECTIONS].masked_fill_(used[:, :DIRECTIONS] > 0, -torch.inf)
                value, pick = info.max(1)
                if k == 2:
                    hard = (pre[:, 0] - .5).abs() < .38
                if method >= 2 and k >= 2:
                    certain = ((pre[:, 0] - .5).abs() >= .38) & ((pre[:, 1] - .5).abs() >= .40)
                    stop = certain | (value < .01)
                    # 限额策略留足一场的两次加测。普通现场不主动取用结余。
                    if method == 3:
                        if k == 2:
                            stop = stop & (bank < MAX_READS - ALLOWANCE)
                        else:
                            stop = stop | ~hard
                    must = (minimum > k) if transfer else torch.zeros_like(stop)
                    settling |= live & must & stop
                    live = live & (k < cap) & (~stop | must)
                    if k >= ALLOWANCE:
                        forced += live & settling
            rows = live.nonzero().flatten()
            action = pick[rows]
            repeat = used[rows, action]
            bit = read(t, rows, action, repeat)
            used[rows, action] += 1
            count += live
            p = prob[rows, :, action]
            mass = weights[rows] * torch.where(bit[:, None], p, 1-p)
            weights[rows] = mass / mass.sum(1, keepdim=True)
            hits = torch.zeros_like(live)
            hits[rows] = bit
            post = marginal(weights)
            steps.append(dict(pre=pre, post=post, pick=pick, hit=hits, live=live))
        memory = post[:, 1:]
        answer = torch.where((post[:, 0] - .5).abs() >= .38, (post[:, 0] > .5).long(), -1)
        left = bank + ALLOWANCE - count if transfer else torch.zeros_like(bank)
        log.append(dict(steps=steps, bank=bank, left=left, count=count, forced=forced,
                        settling=settling, hard=hard,
                        answer=answer, alarm=post[:, 1] <= .40))
        bank = left
    return log


def run_methods(data, tape):
    def read(t, rows, action, repeat):
        slot = DIRECTIONS + (action - DIRECTIONS) * MAX_READS + repeat
        return tape["bits"][t, rows, torch.where(action < DIRECTIONS, action, slot)]

    return [follow(data["table"], data["first"], m, read) for m in range(len(METHODS))]


def describe(i, data, tape, logs):
    def show(t, event):
        a = int(event["pick"][i])
        step = dict(hit=bool(event["hit"][i]), pre=event["pre"][i].tolist(),
                    post=event["post"][i].tolist())
        if a < DIRECTIONS:
            d, frame, site = DESIGNS[int(data["design"][t, i, a])].tolist()
            return dict(step, kind=0, frame=FRAMES[frame], center=SITES[site],
                        paths=data["paths"][t, i, :, d].tolist())
        check = a - DIRECTIONS
        return dict(step, kind=check+1, frame=37, center=[16, 16], point=[16+6*check, 16])

    runs = []
    for log in logs:
        rounds = []
        for t, case in enumerate(log):
            rounds.append(dict(truth=int(tape["truth"][t, i]), bank=PRICE*int(case["bank"][i]),
                               left=PRICE*int(case["left"][i]), forced=bool(case["settling"][i]),
                               hard=bool(case["hard"][i]), alarm=bool(case["alarm"][i]),
                               answer=int(case["answer"][i]),
                               steps=[show(t, e) for e in case["steps"] if e["live"][i]]))
        runs.append(rounds)
    return dict(fault=int(tape["fault"][i]), runs=runs)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    data, tape = prepare(instruments("cpu"), 32, seed, "cpu", report["cal"])
    logs = run_methods(data, tape)
    # 从独立教学流分别选误触发、漏检和正常设备。教学选择不影响 GPU 评分。
    extras = torch.stack([r["count"] > ALLOWANCE for r in logs[-1]]).sum(0)
    ids = [int(extras.masked_fill(tape["fault"] != f, -1).argmax())
           for f in (1, 2, 0) if (tape["fault"] == f).any()]
    examples = [describe(i, data, tape, logs) for i in ids]
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
