"""第三十二课历史复盘。只在两种策略都跑完后，按台、按局比较错误来源。"""
import csv
from pathlib import Path

import torch

from lesson31 import run_methods
from lesson31_eval import collect
from lesson31_world import prepare


def matrix(code):
    # 行为原判断，列为新判断，均按答对、答错、暂缓排序。
    return torch.bincount(code.flatten(), minlength=9).view(3, 3).tolist()


def transitions(code):
    m = matrix(code)
    new = m[0][1] + m[2][1]
    removed = m[1][0] + m[1][2]
    return dict(n=code.numel(), matrix=m, newWrong=new, removedWrong=removed, net=new-removed)


@torch.no_grad()
def sensitivity(data, log):
    """保持当局的起始记忆和测量顺序不动，轮流略去一个已购比特，检查结论会否翻转。"""
    result = []
    for t, case in enumerate(log):
        steps = case["steps"]
        prior = .5 * steps[0]["pre"][:, 1:].repeat(1, 2)
        factors = []
        for s in steps:
            idx = s["pick"][:, None, None].expand(-1, 6, 1)
            p = data["table"][t].gather(2, idx).squeeze(-1)
            q = torch.where(s["hit"][:, None], p, 1-p)
            factors.append(torch.where(s["live"][:, None], q, 1.))
        likelihood = torch.stack(factors)
        mass = (prior * likelihood.prod(0))[None] / likelihood
        prob = mass[:, :, 3:].sum(2) / mass.sum(2).clamp_min(1e-30)
        support = torch.where(case["answer"][None] == 1, prob, 1-prob)
        full = steps[-1]["post"][:, 0]
        result.append(torch.stack([support.amin(0), .5 + (full-.5).abs()], 1))
    return torch.stack(result, 1).cpu()


def summarize(base, previous, device, csv_path=None):
    batches, pairs, counts, extra, rows = [], [], [], [], []
    checks = []
    labels = ("答对", "答错", "暂缓")
    for run in previous["runs"]:
        seed = run["seed"]
        data, tape = prepare(base, run["n"], seed, device, run["cal"], previous["rounds"])
        logs = run_methods(data, tape)
        score = collect(logs, tape)
        result = (~score["correct"]).long() + score["wait"].long()
        fixed, bank = result[1], result[3]
        for i in (1, 3):
            if torch.bincount(result[i].flatten(), minlength=3).tolist() != run["scores"][i]["answers"]:
                raise ValueError(f"第 31 课种子 {seed} 第 {i+1} 组未复现")
        code = fixed * 3 + bank
        reads = score["reads"][3]
        support = sensitivity(data, logs[3])
        checks.append(support)
        pairs.append(code)
        counts.append(reads)
        # 只取跨局组真正付费加测的局。该组第三读后的判断可能已不同于固定组。
        extra.append(score["change"][reads > 3])
        batches.append(dict(seed=seed, **transitions(code)))
        if csv_path is not None:
            truth = tape["truth"].T.cpu()
            for i, t in ((fixed == 1) ^ (bank == 1)).nonzero().tolist():
                third = int(score["change"][i, t]) // 3 if reads[i, t] >= 3 else None
                rows.append([seed, i+1, t+1, ("正常", "误触发", "漏检")[score["fault"][i]],
                             ("模型偏移", "双机共偏")[truth[i, t]], int(reads[i, t]),
                             labels[fixed[i, t]], labels[third] if third is not None else "",
                             labels[bank[i, t]], int(score["forced"][3, i, t]),
                             round(float(support[i, t, 0]), 6) if bank[i, t] != 2 else ""])

    code, reads = torch.cat(pairs), torch.cat(counts)
    overall = transitions(code)
    groups = [dict(label=label, **transitions(code[mask])) for label, mask in
              (("省到两读", reads == 2), ("仍读三次", reads == 3), ("加到四五读", reads > 3))]
    after = matrix(torch.cat(extra))
    if after != previous["afterThree"]["all"]:
        raise ValueError("第 31 课加测前后转移表未复现")
    changed = overall["newWrong"] + overall["removedWrong"]
    low, confidence = torch.cat(checks).unbind(2)
    answered = (code % 3 != 2)
    fragile = answered & (low <= .5)
    errors = code % 3 == 1
    # 相同保留数量，比较仅按原终局概率排序的对照。
    kept = int((answered & ~fragile).sum())
    order = confidence[answered].argsort(descending=True, stable=True)
    check = dict(kept=kept, flagged=int(fragile.sum()), newFlagged=int((fragile & errors & (code//3 != 1)).sum()),
                 wrongFlagged=int((fragile & errors).sum()), rightFlagged=int((fragile & ~errors).sum()),
                 wrongLeft=int((~fragile & errors).sum()), rankedWrong=int(errors[answered][order[:kept]].sum()))
    if csv_path is not None:
        assert len(rows) == changed
        with Path(csv_path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["种子", "台号从1起", "局号从1起", "主门状态", "真实原因", "跨局读数次数",
                             "固定组终局", "跨局组第三读后", "跨局组终局", "跨局组受约束加测次数",
                             "逐一略去读数后原结论的最低支持概率"])
            writer.writerows(rows)
    return dict(**overall, fixedWrong=sum(overall["matrix"][1]),
                bankWrong=sum(row[1] for row in overall["matrix"]),
                byReads=groups, afterThree=after, batches=batches, rows=changed, sensitivity=check)
