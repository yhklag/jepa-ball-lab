"""第二十八课。用 CUDA 拟合光门响应，固定策略后在新开场上检验同成本的实验设计。"""
import json

import torch
import torch.nn.functional as F

from lesson20_train import precise_gpu
from lesson21_world import DIRECTIONS
from lesson27 import instruments
from lesson27_world import COSTS
from lesson28 import (LIMIT, METHODS, MIN_GAIN, PRICE, RUNS, THRESHOLD, WEIGHTS, Gate, decide,
                      diagnose, follow, gain, hypotheses, margins, nearer_b, probabilities, replay, screen,
                      simulate_methods)
from lesson28_world import DESIGNS, FRAMES, NOVEL, RADIUS, SITES, scenes

SEEDS = (2801, 2811, 2821)
FIT, CAL, TEST = 2048, 512, 512


def avg(x):
    return round(float(x.float().mean()), 7) if x.numel() else None


def paths_of(visible):
    return hypotheses(visible["m"], visible["a"], visible["b"], visible["predicted"])[1]


def fit_gate(visible, exam):
    net = Gate().cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=.06)
    margin = margins(paths_of(visible))[:, :, ~NOVEL].contiguous()
    times = DESIGNS[~NOVEL, 1].cuda()
    target = exam["hit"][:, :, ~NOVEL].float().contiguous()
    for _ in range(120):
        loss = F.binary_cross_entropy_with_logits(net(margin, times), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("光门响应拟合失败")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def calibrate(net, visible):
    """用另一批开场选择固定基线和各维度的锁定值。只使用训练组合。"""
    p = probabilities(net, paths_of(visible))
    info = gain(p, p.new_full((len(p),), .5))
    info[:, NOVEL] = 0
    fixed, covered = [], torch.zeros_like(info[:, 0])
    remaining = info.clone()
    for _ in range(LIMIT):
        col = int((remaining - covered[:, None]).relu().mean(0).argmax())
        fixed.append(col)
        covered = torch.maximum(covered, info[:, col])
        remaining[:, col] = -1
    # 锁住一个维度时，以该维度每个值下能达到的平均最大信息增益评分。
    locks = []
    for field in DESIGNS.T:
        values = [info[:, field == j].amax(1).mean() for j in field.unique()]
        locks.append(int(torch.stack(values).argmax()))
    return dict(fixed=fixed, locks=locks)


def revisit():
    """重审上一课录下的盲区。只有付费后，才知道该独立来源是否失效。"""
    demo = json.loads((RUNS / "lesson27.json").read_text("utf8"))
    result = []
    for case in demo["examples"][1:4]:
        options = {0, 2}
        paid, attempts = 0, []
        while options:
            pick = screen(0 in options, 2 in options)
            attempts.append(pick)
            paid += COSTS[pick]
            reading = case["marker"] if pick == 0 else case["paths"][2]
            if reading is not None:
                break
            options.remove(pick)
        before = case["runs"][4][-1]
        result.append(dict(name=case["name"], previous=before["cost"], cost=paid,
                           probes=attempts, found=bool(options), seed=demo["seed"]))
    return result


def old_trials(v, exam):
    m, a = v["m"][:, None], v["a"][:, None]
    paired = torch.tensor([0, 1], device=m.device).expand(len(m), -1)
    independent = nearer_b(m, a, exam["external_b"])
    shared = nearer_b(m, a, v["b"][:, None]).expand_as(paired)
    vote = dict(independent=avg(independent == paired), shared=avg(shared == paired),
                falseBlame=avg(~shared[:, 1]))
    rows = []
    for name, mark, other in (("随场标记与共用 B", False, False), ("独立相机 B", False, True),
                               ("外部固定标记", True, False)):
        action = screen(mark, other)
        if action == 0:
            z = exam["external_mark"]
            delta = (m - a).mean(2)
            answer = ((z + delta).norm(dim=-1) < z.norm(dim=-1)).long()
            choice = "读取外部标记"
        elif action == 2:
            answer = independent.long()
            choice = "开启独立 B"
        else:
            answer = torch.full_like(paired, -1)
            choice = "提前暂缓"
        rows.append(dict(name=name, cost=COSTS[action] if action is not None else 0, full=sum(COSTS),
                         rank=1 + int(action is not None), correct=avg(answer == paired),
                         wrong=avg((answer >= 0) & (answer != paired)), abstain=avg(answer < 0),
                         choice=choice))
    return rows, vote


def summarize(data):
    answer, count, first, novel = data.T
    truth = torch.arange(len(answer), device=answer.device) % 2
    yes = answer >= 0
    correct = answer == truth
    return dict(correct=avg(correct), wrong=avg(yes & ~correct), abstain=avg(~yes),
                cost=avg(PRICE * count), answered=avg(correct[yes]), recall=avg(answer[1::2] == 1),
                falseAlarm=avg(answer[::2] == 1), first=avg(first == truth), noTest=avg(count == 0),
                newFirst=avg(novel[count > 0]), counts=[int(correct.sum()), int((yes & ~correct).sum()),
                                                        int((~yes).sum())])


def hidden_wiring(net, rule, v, exam):
    # 甲、乙各加一个配对对照「只有 A 偏」。控制器不接收接线图或场景编号。
    m, a, predicted = [v[k].repeat_interleave(3, 0) for k in ("m", "a", "predicted")]
    b = torch.stack([v["b"], v["b"], exam["external_b"][:, 1]], 1).flatten(0, 1)
    hit = exam["hit"][:, [0, 1, 1]].flatten(0, 1)
    out = diagnose(net, rule, m, a, b, predicted, lambda idx, j: hit[idx, j])
    return torch.stack([torch.bincount(side % 4, minlength=4) for side in out.view(-1, 3).T])


def noise_check(p, exam, answer, rule):
    # 仅事后重做实验。使用相同的推演与控制器，消除光门噪声，让后续选择随新读数改变。
    site = exam["physical"].new_tensor(SITES)[DESIGNS[:, 2]]
    clean_hit = (exam["physical"] - site).norm(dim=-1).flatten(0, 1) <= RADIUS
    _, other = follow(p.repeat_interleave(2, 0), len(METHODS) - 1, rule, None,
                      lambda idx, j: clean_hit[idx, j])
    truth = torch.arange(len(answer), device=answer.device) % 2
    bad = (answer >= 0) & (answer != truth)
    return torch.stack([(bad & (other == truth)).sum(), (bad & (other < 0)).sum(),
                        (bad & (other >= 0) & (other != truth)).sum(),
                        ((other >= 0) & (other != truth)).sum()])


@torch.no_grad()
def evaluate(net, rule, batch, seed):
    visible, exam = batch
    rows, vote = old_trials(visible, exam)
    _, _, p, logs = simulate_methods(net, visible, exam["hit"], rule, seed)
    data = []
    for steps, answer in logs:
        tests = torch.stack([s[0] for s in steps])
        count = (tests >= 0).sum(0)
        novel = NOVEL.to(p.device)[tests[0].clamp_min(0)]
        data.append(torch.stack([answer, count, decide(steps[0][2]), novel.long()], 1).cpu())
    brier = (p - exam["hit"].float()).square()
    matrix = hidden_wiring(net, rule, visible, exam)
    check = noise_check(p, exam, logs[-1][1], rule)
    return dict(screen=rows, vote=vote, scores=[summarize(z) for z in data],
                hidden=matrix.tolist(), noiseCheck=check.tolist(),
                brier=[avg(brier[:, :, mask]) for mask in (~NOVEL, NOVEL)]), torch.stack(data)


def train():
    base = instruments("cuda")
    reports, trials = [], []
    for seed in SEEDS:
        start = seed * 100
        net = fit_gate(*scenes(base, FIT, start, "cuda"))
        rule = calibrate(net, scenes(base, CAL, start + 1, "cuda")[0])
        report, data = evaluate(net, rule, scenes(base, TEST, start + 2, "cuda"), start + 2)
        reports.append(dict(report, seed=seed, **rule, slope=net.log_slope.exp().tolist(),
                            intercept=net.intercept.tolist()))
        trials.append(data)
        if seed == SEEDS[0]:
            saved = dict(gate=net.cpu().state_dict(), **rule)
        print(seed, rule, report["scores"][-1], flush=True)
    rows = torch.cat(trials, 1)
    screen_rows = reports[0]["screen"]
    screens = [dict(row, **{k: avg(torch.tensor([r["screen"][i][k] for r in reports]))
                            for k in ("correct", "wrong", "abstain")}) for i, row in enumerate(screen_rows)]
    vote = {k: avg(torch.tensor([r["vote"][k] for r in reports])) for k in reports[0]["vote"]}
    # 一对甲乙只算一个独立开场，配对比较全组合相对于各基线的正确率。
    right = (rows[:, :, 0] == torch.arange(rows.size(1)) % 2).float().reshape(len(rows), -1, 2).mean(2)
    diff = right[-1] - right
    report = dict(device=torch.cuda.get_device_name(), n=right.size(1), fit=FIT, cal=CAL, seeds=SEEDS,
                  hidden=torch.tensor([r["hidden"] for r in reports]).sum(0).tolist(),
                  noiseCheck=torch.tensor([r["noiseCheck"] for r in reports]).sum(0).tolist(),
                  revisit=revisit(), radius=RADIUS, threshold=THRESHOLD, minGain=MIN_GAIN, dirs=DIRECTIONS,
                  frames=FRAMES, sites=SITES, screen=screens, vote=vote, methods=METHODS,
                  scores=[summarize(z) for z in rows], pairedSE=(diff.std(1) / right.size(1)**.5).tolist(),
                  runs=reports)
    demo = replay(7, report, saved)
    blob = json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    torch.save(saved, WEIGHTS)
    (RUNS / "lesson28.json").write_text(blob, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        train()
