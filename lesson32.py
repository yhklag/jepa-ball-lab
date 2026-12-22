"""第三十二课。球路预测与设备记忆分开，所有策略从相同潜在结果中按次付费。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28 import PRICE, gain
from lesson28_world import DESIGNS, FRAMES, SITES
from lesson31_wiring import PAIRS
from lesson32_memory import infer
from lesson32_world import prepare

REPORT = RUNS / "lesson32.json"
METHODS = ("每次清空", "一直累积", "固定 1%", "动态怀疑", "经验再用", "可靠性加权")


def chase(table, sensors, read):
    """同一周期的多次读数共享隐含偏移和主门故障，不能逐次重新抽取可靠性。"""
    rounds, n = table.shape[:2]
    groups = sensors.size(0)
    bank = torch.zeros(groups*n, device=table.device, dtype=torch.long)
    log = []
    for t in range(rounds):
        # 对照组只取概率最大的设备状态，末组一直保留完整分布。
        prior = sensors[:, t].flatten(0, 1)
        point = torch.zeros_like(prior).scatter_(1, prior.argmax(1, keepdim=True), 1.)
        weight = torch.cat([point[:-n], prior[-n:]])[:, None, :].expand(-1, 2, -1)*.5
        candidates = table[t].repeat(groups, 1, 1, 1)
        used = torch.zeros_like(candidates[:, 0, 0], dtype=torch.bool)
        live = torch.ones_like(bank, dtype=torch.bool)
        count = torch.zeros_like(bank)
        steps = []
        for k in range(5):
            worlds = weight.sum(-1)
            before = worlds[:, 1]
            if k >= 2:
                if k == 2:
                    hard = worlds.amax(1) < .88
                # 每周期拨三读，最多带两读到下期，末期不能留余额或向未来借钱。
                minimum = bank + 3 - (2 if t+1 < rounds else 0)
                live = live & (k < bank+3) & ((k < minimum) | (hard & (worlds.amax(1) < .88)))
            # 每个方向只用一次，根据当前设备与球路的联合判断选择下一次追球。
            probs = (weight[..., None]*candidates).sum(2)/worlds[..., None].clamp_min(1e-30)
            info = gain(probs.clamp(0, 1), before.clamp(0, 1))
            pick = info.masked_fill(used, -torch.inf).argmax(1)
            rows = live.nonzero().flatten()
            action = pick[rows]
            bit = read(t, rows % n, action)
            p = candidates[rows, :, :, action]
            updated = weight[rows] * torch.where(bit[:, None, None], p, 1-p)
            weight[rows] = updated / updated.sum((1, 2), keepdim=True).clamp_min(1e-30)
            used[rows, action] = True
            count += live
            hit = torch.zeros_like(live)
            hit[rows] = bit
            steps.append(torch.stack([pick, hit, before, weight[:, 1].sum(1)], 1))
        left = bank + 3 - count
        belief = weight.sum(2)
        answer = torch.where(belief.amax(1) >= .88, belief.argmax(1), -1)
        log.append(dict(bank=bank, left=left, count=count, answer=answer,
                        prob=belief[:, 1], steps=torch.stack(steps, 1)))
        bank = left
    return {k: torch.stack([r[k] for r in log], 1).unflatten(0, (groups, n)) for k in log[0]}


def run_methods(data, tape, cal):
    mem = [infer(data["bits"], cal, i) for i in range(5)]
    mem.append(mem[-1])
    sensors = torch.stack([m["sensor"] for m in mem])

    def read(t, rows, action):
        return tape["hit"][t, rows, action]

    return mem, chase(data["table"], sensors, read)


def masks(actual):
    """只用于事后打分和教学。区分首次遇到的片段和旧环境回归的片段。"""
    changed = torch.zeros_like(actual, dtype=torch.bool)
    changed[1:] = actual[1:] != actual[:-1]
    seen = torch.nn.functional.one_hot(actual, 21).cumsum(0)
    visited = seen.gather(2, actual[..., None]).squeeze(-1) > 1
    time = torch.arange(len(actual), device=actual.device)[:, None]
    start = (changed*time).cummax(0).values
    returning = visited.gather(0, start)
    return changed, returning, time-start


def describe(i, data, tape, mem, log):
    changed, returning, _ = masks(tape["actual"])
    runs = []
    for m, memory in enumerate(mem):
        cases = []
        for t, bits in enumerate(data["bits"][:, i]):
            def field(key):
                return log[key][m, i, t]

            steps = []
            for a, bit, pre, post in field("steps")[:int(field("count"))].tolist():
                d, frame, site = DESIGNS[int(data["design"][t, i, int(a)])].tolist()
                steps.append(dict(hit=bool(bit), pre=pre, post=post, center=SITES[site],
                                  frame=FRAMES[frame], paths=data["paths"][t, i, :, d].tolist()))
            case = {k: v[t, i].tolist() for k, v in memory.items()}
            cases.append(dict(case, truth=int(tape["truth"][t, i]), actual=int(tape["actual"][t, i]),
                              changed=bool(changed[t, i]), returning=bool(returning[t, i]),
                              gates=PAIRS[t % 3], bits=bits.int().tolist(), answer=int(field("answer")),
                              bank=PRICE*int(field("bank")), left=PRICE*int(field("left")), steps=steps))
        runs.append(cases)
    return dict(runs=runs)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    cal = report["cal"]
    data, tape = prepare(instruments("cpu"), 4, seed, "cpu", cal)
    mem, log = run_methods(data, tape, cal)
    return dict(report, seed=seed, examples=[describe(i, data, tape, mem, log) for i in (1, 0)])


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
