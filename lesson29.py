"""第二十九课。先做初判，再用另一扇光门尝试证伪。控制器只能购买一次一个比特。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28 import (LIMIT, MIN_GAIN, PRICE, Gate, gain, hypotheses, probabilities, update)
from lesson28_world import DESIGNS, FRAMES, RADIUS, SITES, scenes
from lesson29_world import OFFSETS, readings

METHODS = ("90% 停", "99% 停", "同源复核", "独立复核", "独立证伪", "故障感知复核", "故障感知证伪")
ALARM = .60
REPORT = RUNS / "lesson29.json"


def model(cal, device):
    gate = Gate().to(device).eval().requires_grad_(False)
    gate.log_slope.copy_(torch.tensor(cal["slope"], device=device).log())
    gate.intercept.copy_(torch.tensor(cal["intercept"], device=device))
    return gate


def predictions(visible, cal):
    """只接受给定的 JEPA 推演和相机。未知偏移方向的四种可能分别保留。"""
    _, paths = hypotheses(visible["m"], visible["a"], visible["b"], visible["predicted"])
    gate = model(cal, paths.device)
    p = probabilities(gate, paths)
    fp, fn = cal["flips"]
    d, t, r = DESIGNS.to(p.device).T
    frame = p.new_tensor(FRAMES, dtype=torch.long)[t] - 32
    site = p.new_tensor(SITES)[r]

    def curve(time, center):
        distance = (paths[:, :, d, time] - center).norm(dim=-1)
        return gate(RADIUS - distance, t).sigmoid().clamp(.001, .999)

    shifted = [curve(frame, site + p.new_tensor(offset)) for offset in OFFSETS]
    rates = torch.stack([p, p + fp * (1 - p), p * (1 - fn), curve(frame - 2, site), *shifted], 2)
    return paths, rates


def falsify(p, belief):
    """替代解释为真时，下一比特平均能给它多少对数证据。两个结果均参与评分。"""
    a, b = p.unbind(1)
    ahead = belief[:, None] >= .5
    alt = torch.where(ahead, a, b)
    lead = torch.where(ahead, b, a)
    return alt * (alt / lead).log2() + (1 - alt) * ((1 - alt) / (1 - lead)).log2()


def decide(p, threshold=.90):
    return torch.where(p <= 1 - threshold, 0, torch.where(p >= threshold, 1, -1))


def follow(rates, priors, method, read):
    """甲乙共享预测。每一步先冻结门、实验和两种可能的结果，再收取本次读数。"""
    aware = method in (5, 6)
    challenge = method in (4, 6)
    threshold = .99 if method == 1 else .90
    base = rates[:, :, 0]
    mixed = (rates * priors[None, None, :, None]).sum(2)
    n = len(rates) * 2
    rows = torch.arange(n, device=rates.device)
    pair = rows // 2
    posterior = rates.new_full((n,), .5)
    joint = (.5 * priors).expand(n, 2, -1).clone()
    unused = torch.ones(n, base.size(-1), dtype=torch.bool, device=rates.device)
    stopped = torch.zeros_like(rows, dtype=torch.bool)
    reviews = torch.zeros_like(rows)
    history = []
    for _ in range(LIMIT):
        confident = decide(posterior, threshold) >= 0
        stopped |= confident & ((reviews > 0) | (method < 2))
        review = ((reviews > 0) | confident) & ~stopped
        # 初判过程对各复核策略严格相同。进入复核才用主门的全部已购证据重估。
        prior = torch.where(review & aware, joint[:, 1].sum(1), posterior)
        p = torch.where((review & aware)[:, None, None], mixed[pair], base[pair])
        info = gain(p, prior)
        score = torch.where(review[:, None], falsify(p, prior), info) if challenge else info
        choice = score.masked_fill(~unused, -1).argmax(1)
        # 初判沿用第 28 课的筛选门槛。复核机会按相同协议付费，允许挑战高置信判断。
        stopped |= ~review & (info[rows, choice] < MIN_GAIN)
        which = torch.where(review, 1 if method == 2 else 2 + reviews, 0)
        probs = p[rows, :, choice]
        on = update(prior, probs, torch.ones_like(review))
        off = update(prior, probs, torch.zeros_like(review))
        live = rows[~stopped]
        bit = torch.zeros_like(review)
        bit[live] = read(live, which[live], choice[live])
        posterior = torch.where(stopped, posterior, torch.where(bit, on, off))
        if aware:
            # 同一主门的问题在本局保持不变，多次证据先连乘再对故障求和。
            # 每次独立复核均来自新控制器，边缘化它自己的故障，不与主门绑定。
            conditional = rates[pair, :, :, choice]
            likelihood = torch.where(review[:, None, None], probs[:, :, None], conditional)
            weight = torch.where(bit[:, None, None], likelihood, 1 - likelihood)
            joint *= torch.where(stopped[:, None, None], 1., weight)
            joint /= joint.sum((1, 2), keepdim=True)
        alarm = torch.where(review & aware, 1 - joint[:, :, 0].sum(1), -1.)
        history.append(dict(pick=choice.masked_fill(stopped, -1), gate=which, review=review,
                            prior=prior, post=posterior, p=probs, on=on, off=off, hit=bit, alarm=alarm))
        unused[live, choice[live]] = False
        reviews += review.long()
    return history, decide(posterior, threshold)


def run_methods(rates, cal, hit):
    tape = hit.flatten(0, 1)

    def read(rows, gate, pick):
        return tape[rows, gate, pick]

    priors = rates.new_tensor(cal["priors"])
    return [follow(rates, priors, i, read) for i in range(len(METHODS))]


def describe(name, i, paths, exam, tape, logs):
    k, side = divmod(i, 2)
    issues = tape["state"][k].tolist()

    def xy(z):
        return z.double().numpy().round(5).tolist()

    runs = []
    for steps, answer in logs:
        trace = []
        for event in steps:
            pick = int(event["pick"][i])
            if pick < 0:
                break
            gate = int(event["gate"][i])
            d, t, r = DESIGNS[pick].tolist()
            delayed = issues[gate] == 4
            actual = exam["earlier" if delayed else "physical"][k, side, pick]
            center = tape["shift"][k, gate] + paths.new_tensor(SITES[r])
            alarm = float(event["alarm"][i])
            trace.append(dict(gate=gate, dir=d, frame=FRAMES[t], site=r, paths=xy(paths[k, :, d]),
                              prior=float(event["prior"][i]), post=float(event["post"][i]),
                              p=xy(event["p"][i]), on=float(event["on"][i]), off=float(event["off"][i]),
                              hit=bool(event["hit"][i]), review=bool(event["review"][i]),
                              alarm=alarm if alarm >= 0 else None, actual=xy(actual), center=xy(center),
                              readFrame=FRAMES[t] - 2 * delayed))
        runs.append(dict(answer=int(answer[i]), cost=PRICE * len(trace),
                         posterior=float(steps[-1]["post"][i]), steps=trace))
    return dict(name=name, truth=side, issues=issues, runs=runs)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    base = instruments("cpu")
    cal = report["runs"][0]["cal"]
    examples = []
    # 先复现上课网页的第三对甲。再从独立教学批次抽取固定序号，含暂缓、翻案和共同故障。
    # 教学样本按种子 7 选择，不参与评价，更换种子仍使用相同序号。
    for n, indices in ((3, [4]), (144, [1, 50, 4, 91, 236, 46, 179])):
        visible, exam = scenes(base, n, seed, "cpu")
        paths, rates = predictions(visible, cal)
        tape = readings(exam, seed, clean=n == 3, showcase=n != 3)
        logs = run_methods(rates, cal, tape["hit"])
        for index in indices:
            name = "上课开场三 · 甲" if n == 3 else f"现场 {len(examples)}"
            examples.append(describe(name, index, paths, exam, tape, logs))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
