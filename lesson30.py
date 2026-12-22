"""第三十课。按主门状态、未知接线和两种物理解释推演实验的价值。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28 import PRICE, gain
from lesson28_world import DESIGNS, FRAMES, RADIUS, SITES, scenes
from lesson29 import predictions
from lesson29_world import OFFSETS
from lesson30_world import FIXTURES, hidden

METHODS = ("只追球", "固定校准", "主动校准", "用满预算", "自主决策")
WAIT, MISS, FALSE, FEE = .12, .18, .27, .015
REPORT = RUNS / "lesson30.json"


def states(cal, device):
    # 旧标定记录中一半的偏移来自共享控制器。只采用比例，不使用真实接线。
    prior = torch.tensor(cal["priors"], device=device)
    return torch.cat([prior[:4], prior[4:] * .5, prior[4:] * .5])


def fixture_rates(cal, device):
    positions = torch.tensor(FIXTURES, device=device)
    past, now = positions.unbind(1)
    fp, fn = cal["flips"]

    def trigger(x):
        return torch.special.ndtr((RADIUS - x.norm(dim=-1)) / .36)

    p = trigger(now)
    shifted = trigger(now - now.new_tensor(OFFSETS)[:, None])
    return torch.cat([torch.stack([p, p + fp * (1-p), p * (1-fn), trigger(past)]), shifted])


def main_rates(p):
    return torch.cat([p, p[..., 4:, :]], -2)


def auxiliary(p, prior, gate):
    """P(亮 | 接线、主门故障)。同源且共同故障时偏移绑定，否则积分掉副门自身故障。"""
    all_rates = main_rates(p)
    overall = (all_rates.transpose(-1, -2) @ prior).unsqueeze(-2)
    local = (p.transpose(-1, -2) @ (prior[:8] / prior[:8].sum())).unsqueeze(-2)
    partner = torch.cat([local.expand_as(p), p[..., 4:, :]], -2)
    return torch.stack([partner if gate == j else overall.expand_as(partner)
                        for j in (1, 2, 3)], -3)


def candidates(visible, cal):
    paths, rates = predictions(visible, cal)
    n = len(paths)
    device = paths.device
    prior = states(cal, device)
    # 360 个追球设计先按健康光门的信息增益分方向各选一个，限制两步搜索规模。
    info = gain(rates[:, :, 0], paths.new_full((n,), .5))
    best = info.argmax(1)
    indices = info.view(n, 8, -1).argmax(2) + 45 * torch.arange(8, device=device)
    head = main_rates(rates.gather(-1, best[:, None, None, None].expand(n, 2, 8, 1)))
    head = head.squeeze(-1)[:, :, None].expand(n, 2, 3, 12)
    shortlist = rates.gather(-1, indices[:, None, None].expand(n, 2, 8, 8))
    chase = torch.cat([auxiliary(shortlist, prior, g) for g in (1, 2, 3)], -1)
    standard = main_rates(fixture_rates(cal, device)).expand(n, 2, 3, -1, -1)
    table = torch.cat([chase, standard], -1).flatten(1, 3)
    # 每行一个实际世界，两种真相使用完全相同的预测。已用过的追球设计不再重复。
    design = torch.cat([indices.repeat(1, 3), torch.arange(len(FIXTURES), device=device).expand(n, -1)], 1)
    gate = torch.arange(1, 4, device=device).repeat_interleave(8)
    gate = torch.cat([gate, gate.new_zeros(len(FIXTURES))])
    available = (design != best[:, None]) | (gate == 0)
    return dict(paths=paths, prior=prior, head=head.flatten(1), best=best,
                table=table, design=design, gate=gate, available=available)


def indicators(device):
    world, _, state = torch.cartesian_prod(torch.arange(2), torch.arange(3), torch.arange(12)).T
    return torch.stack([world == 0, world == 1, state == 0, state != 0]).float().to(device)


def terminal(x):
    """允许未归一化概率质量。前两列为甲乙，后两列为主门正常和故障。"""
    a, b, ok, bad = x.unbind(-1)
    fault = torch.minimum(ok * FALSE, bad * MISS)
    return torch.stack([torch.minimum(a, b) + fault, (a + b) * WAIT + fault], -1)


def costs(belief, table, features, compatible, last, forced):
    # 只需四项概率质量。对后续每一种可能读数分别挑选最优动作，再求期望。
    weight = features * belief[:, None]
    total = weight.sum(2)
    on = (weight @ table).transpose(1, 2)
    off = total[:, None] - on
    end = terminal(total)
    stop_on, stop_off = terminal(on).amin(-1), terminal(off).amin(-1)
    if last:
        return end, FEE + stop_on + stop_off
    both = (table.transpose(1, 2)[:, None] @ (weight[..., None] * table[:, None])).movedim(1, -1)

    def after(mass, yes, stop):
        future = terminal(yes).amin(-1) + terminal(mass[:, :, None] - yes).amin(-1)
        second = future.masked_fill(~compatible, torch.inf).amin(-1) + FEE * mass[..., :2].sum(-1)
        return second if forced else torch.minimum(stop, second)

    return end, FEE + after(on, both, stop_on) + after(off, on[:, None] - both, stop_off)


def commit(belief, likelihood, bit):
    updated = belief * torch.where(bit[:, None], likelihood, 1 - likelihood)
    return updated / updated.sum(1, keepdim=True).clamp_min(1e-12)


def compatible_actions(gate, design):
    g = gate[:, None]
    hardware = ((g != gate) | (g == 0))
    repeat = (design[:, :, None] == design[:, None]) & ((g == 0) == (gate == 0))
    return hardware & ~repeat


def follow(c, method, read):
    """控制端仅从回调取得已选的一扇门的一次读数。每局第一笔开场观测也计费。"""
    n = len(c["best"]) * 2
    device = c["best"].device
    rows = torch.arange(n, device=device)
    pair, gate = rows // 2, c["gate"]
    table, design = c["table"][pair], c["design"][pair]
    features = indicators(device)
    belief = (c["prior"] / 6).repeat(n, 6)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    legal = c["available"][pair].clone()
    compatible = compatible_actions(gate, design)
    events = []

    def observe(which, pick, prob, loss=None):
        nonlocal belief
        live = rows[alive]
        bit = torch.zeros_like(alive)
        bit[live] = read(live, which[live], pick[live], len(events) > 0)
        before = belief @ features.T
        weighted = (belief * prob) @ features[:2].T
        rates = weighted / before[:, :2].clamp_min(1e-12)
        belief = torch.where(alive[:, None], commit(belief, prob, bit), belief)
        events.append(dict(live=alive.clone(), gate=which, pick=pick, p=rates, hit=bit,
                           pre=before, post=belief @ features.T, loss=loss))

    observe(torch.zeros_like(rows), c["best"][pair], c["head"][pair])
    saved_loss = belief.new_full((n, 4), torch.inf)
    for step in (1, 2):
        # 仅追球及两种校准对照都保留最后一次追球，三种均花满 9 点。
        check = gate == 0
        if method == 0:
            legal &= ~check
        if method in (1, 2) and step == 2:
            legal &= ~check
        if method in (1, 2) and step == 1:
            if method == 1:
                choice = torch.full_like(rows, 24 + 2)  # 从远处到门心
            else:
                mass = belief @ features[2:].T
                joint = (features[2:] * belief[:, None]) @ table
                rates = (joint / mass[..., None].clamp_min(1e-12)).clamp(0, 1)
                signal = gain(rates, mass[:, 1].clamp(0, 1))
                choice = signal.masked_fill(~(legal & check), -1).argmax(1)
            comparison = None
        else:
            end, cost = costs(belief, table, features, compatible & legal[:, None],
                              step == 2, method != 4)
            cost.masked_fill_(~legal, torch.inf)
            choice = cost.argmin(1)
            comparison = None
            if method >= 3:
                chase = cost.masked_fill(check, torch.inf).amin(1)
                test = cost.masked_fill(~check, torch.inf).amin(1)
                comparison = torch.cat([torch.stack([chase, test], 1), end], 1)
                if method == 4:
                    stop = alive & (end.amin(1) <= cost.amin(1))
                    saved_loss[stop] = comparison[stop]
                    alive &= ~stop
                else:
                    comparison[:, 2:] = torch.inf
        if not legal[rows, choice].all():
            raise RuntimeError("选中了已使用或被屏蔽的实验")
        observe(gate[choice], design[rows, choice], table[rows, :, choice], comparison)
        legal &= compatible[rows, choice]
    final = belief @ features.T
    end = terminal(final)
    saved_loss[alive, 2:] = end[alive]
    answer = torch.where(end[:, 0] <= end[:, 1], final[:, :2].argmax(1), -1)
    alarm = final[:, 3] * MISS >= final[:, 2] * FALSE
    return events, answer, alarm, saved_loss


def run_methods(c, tape):
    def read(i, g, j, after_first):
        if not after_first:
            return tape["hit"][i // 2, i % 2, g, j]
        known = g == 0
        result = torch.empty_like(known)
        result[known] = tape["known"][i[known] // 2, 0, j[known]]
        other = i[~known]
        result[~known] = tape["hit"][other // 2, other % 2, g[~known], j[~known]]
        return result

    return [follow(c, m, read) for m in range(len(METHODS))]


def describe(i, c, tape, exam, logs):
    k, side = divmod(i, 2)
    issues = tape["state"][k].tolist()

    def belief(x):
        return dict(world=float(x[i, 1]), fault=float(x[i, 3]))

    def losses(x):
        if x is None:
            return [None] * 4
        return [float(v) if v.isfinite() else None for v in x[i]]

    runs = []
    for events, answer, alarm, loss in logs:
        steps = []
        for position, event in enumerate(events):
            if not event["live"][i]:
                break
            j, g = int(event["pick"][i]), int(event["gate"][i])
            late = issues[g] == 4
            check = position > 0 and g == 0
            if check:
                fixture = torch.tensor(FIXTURES[j]) + 16
                actual = fixture[0 if late else 1]
                frame, site = 37, 4
                details = dict(fixture=fixture.tolist())
            else:
                d, t, site = DESIGNS[j].tolist()
                frame = FRAMES[t]
                actual = exam["earlier" if late else "physical"][k, side, j]
                details = dict(dir=d, paths=c["paths"][k, :, d].tolist())
            center = tape["shift"][k, g] + torch.tensor(SITES[site])
            steps.append(dict(action=int(check), pre=belief(event["pre"]), post=belief(event["post"]),
                              p=event["p"][i].tolist(), hit=bool(event["hit"][i]), gate=g,
                              loss=losses(event["loss"]), cost=PRICE * position, frame=frame, site=site,
                              actual=actual.tolist(), center=center.tolist(), readFrame=frame-2*late, **details))
        cost = len(steps) * PRICE
        end = steps[-1]["post"]
        steps.append(dict(action=3 if answer[i] < 0 else 2, pre=end, post=end, cost=cost, loss=losses(loss)))
        runs.append(dict(answer=int(answer[i]), alarm=bool(alarm[i]), cost=cost, steps=steps))
    return dict(truth=side, issues=issues, partner=int(tape["partner"][k]), runs=runs)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    visible, exam = scenes(instruments("cpu"), 32, seed, "cpu")
    tape = hidden(exam, seed)
    c = candidates(visible, report["runs"][0]["cal"])
    logs = run_methods(c, tape)
    examples = []
    # 按种子 7 选定教学样本，含正确、错误、提前接受和暂缓，批量评分另用未选开场。
    for i in (2, 3, 26, 28, 19, 17, 22, 35):
        examples.append(dict(name=f"现场 {len(examples)+1}", **describe(i, c, tape, exam, logs)))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
