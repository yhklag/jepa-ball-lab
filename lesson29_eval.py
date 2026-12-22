"""CUDA 配对评测。历史重放、全新双胞胎的正常对照与随机故障均使用同一套策略。"""
import csv
import json

import torch

from lesson20_train import precise_gpu
from lesson21_world import DIRECTIONS
from lesson27 import instruments
from lesson28 import LIMIT, PRICE, follow as original_follow
from lesson28_world import FRAMES, RADIUS, SITES, scenes
from lesson29 import ALARM, METHODS, REPORT, RUNS, decide, predictions, run_methods
from lesson29_world import FAULTS, GATES, bench, readings

SEEDS = (2901, 2911, 2921)
N = 512


def avg(x):
    return round(float(x.float().mean()), 7) if x.numel() else None


def records(logs, state):
    rows = []
    for steps, answer in logs:
        picks = torch.stack([s["pick"] for s in steps])
        review = torch.stack([s["review"] for s in steps])
        checked = review.any(0)
        first = review & (review.cumsum(0) == 1)
        after = (torch.stack([s["post"] for s in steps]) * first).sum(0)
        before = (torch.stack([s["prior"] for s in steps]) * first).sum(0)
        risk = torch.stack([s["alarm"] for s in steps])
        last = review & (review.cumsum(0) == review.sum(0))
        rows.append(dict(answer=answer, count=(picks >= 0).sum(0), checked=checked,
                         first=decide(after).masked_fill(~checked, -1),
                         choice=(picks * first).sum(0).masked_fill(~checked, -1),
                         final=steps[-1]["post"], reweight=before,
                         risk=risk.amax(0), finalRisk=(risk * last).sum(0)))
    result = {k: torch.stack([r[k] for r in rows]).cpu() for k in rows[0]}
    result["fault"] = state[:, 0].repeat_interleave(2).cpu()
    return result


def metrics(answer, truth, count):
    right = answer == truth
    wrong = (answer >= 0) & ~right
    wait = answer < 0
    return dict(n=len(answer), counts=[int(x.sum()) for x in (right, wrong, wait)],
                correct=avg(right), wrong=avg(wrong), abstain=avg(wait),
                answered=avg(right[~wait]), cost=avg(count * PRICE))


def report(data):
    y = torch.arange(len(data["fault"])) % 2
    a = data["answer"]
    old_bad = (a[0] >= 0) & (a[0] != y)
    old_good = a[0] == y
    bad = (a >= 0) & (a != y)
    risk = data["risk"]
    alarms = risk >= ALARM
    fault = data["fault"]
    scores, matched = [], []
    for i, ans in enumerate(a):
        check = data["checked"][i]
        assessed = risk[i] >= 0
        m = metrics(ans, y, data["count"][i])
        m.update(checked=int(check.sum()), fix=int(((ans == y) & old_bad).sum()),
                 withhold=int(((ans < 0) & old_bad).sum()), still=int((bad[i] & old_bad).sum()),
                 breaks=int((bad[i] & old_good).sum()), retained=int(((ans == y) & old_good).sum()),
                 alarm=avg(alarms[i, assessed & (fault != 0)]),
                 falseAlarm=avg(alarms[i, assessed & (fault == 0)]),
                 brier=avg((data["final"][i] - y).square()),
                 faultBrier=avg((data["finalRisk"][i, assessed] - (fault[assessed] != 0).float()).square()))
        scores.append(m)
        if i < 2:
            matched.append(None)
        else:
            # 相同开场、相同初判、恰好追加一次。全组共用相同的逐局成本。
            assert torch.equal(check, data["checked"][2])
            matched.append(metrics(data["first"][i, check], y[check], data["count"][0, check] + 1))
    groups = []
    for j in range(len(FAULTS)):
        mask = fault == j
        check = mask & data["checked"][-1]
        groups.append(dict(n=int(mask.sum()), checked=int(check.sum()), detect=avg(alarms[-1, check]),
                           wrong=[avg(z[mask]) for z in bad], wait=[avg(z[mask] < 0) for z in a]))
    check = data["checked"][-1]
    d = (bad[-1].float() - bad[-2].float()).reshape(-1, 2).mean(1)
    # 两种选择准则的逐局转移，行是信息增益，列是证伪。顺序均为对、错、暂缓。
    code = torch.where(a < 0, 2, bad.long())
    transitions = torch.bincount(code[-2] * 3 + code[-1], minlength=9).view(3, 3)
    return dict(n=len(y), scores=scores, byFault=groups, matched=matched,
                transitions=transitions.tolist(),
                different=int((data["choice"][-1] != data["choice"][-2]).sum()),
                wrongDeltaSE=float(d.std() / len(d)**.5),
                noRoom=int((old_bad & ~check).sum()),
                weakBefore=int((check & (decide(data["reweight"][-1]) < 0)).sum()),
                oldTiming=[int((old_bad & (data["count"][0] == j)).sum()) for j in range(1, LIMIT + 1)])


def combine(parts):
    return {key: torch.cat([r[key] for r in parts], -1) for key in parts[0]}


def audit_errors(old, seeds):
    labels = {-1: "暂缓", 0: "模型偏移", 1: "双机共偏"}
    with (RUNS / "lesson29_errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["历史种子", "开场序号从1起", "真实原因", "初判花费", "初判置信度", *METHODS])
        for i, answer in enumerate(old["answer"][0].tolist()):
            if answer < 0 or answer == i % 2:
                continue
            p = float(old["final"][0, i])
            out.writerow([seeds[i // (2*N)], i // 2 % N + 1, labels[i % 2], int(old["count"][0, i])*PRICE,
                          round(max(p, 1-p), 6), *(labels[int(z)] for z in old["answer"][:, i])])


@torch.no_grad()
def evaluate(cal, visible, exam, seed, clean):
    _, rates = predictions(visible, cal)
    tape = readings(exam, seed, clean)
    if clean:
        assert torch.equal(tape["hit"][:, :, 0], exam["hit"])
    logs = run_methods(rates, cal, tape["hit"])
    if clean:
        old = exam["hit"].flatten(0, 1)
        steps, answers = original_follow(rates[:, :, 0].repeat_interleave(2, 0), 8, cal, None,
                                         lambda i, j: old[i, j])
        assert torch.equal(answers, logs[0][1])
        for before, after in zip(steps, logs[0][0], strict=True):
            assert torch.equal(before[0], after["pick"])
    return records(logs, tape["state"])


def evaluate_all():
    from lesson29 import replay
    base = instruments("cuda")
    last = json.loads((RUNS / "lesson28.json").read_text("utf8"))
    results = {"historical": [], "control": [], "fresh": []}
    runs = []
    for seed, previous in zip(SEEDS, last["runs"], strict=True):
        cal = {key: previous[key] for key in ("slope", "intercept", "locks", "fixed")}
        cal.update(bench(seed, "cuda"))
        hseed, fseed = previous["seed"] * 100 + 2, seed * 100 + 2
        history = scenes(base, N, hseed, "cuda")
        fresh = scenes(base, N, fseed, "cuda")
        run = dict(seed=seed, historicalSeed=hseed, freshSeed=fseed, cal=cal)
        for name, batch, world, clean in (("historical", history, hseed, True),
                                          ("control", fresh, fseed, True), ("fresh", fresh, fseed, False)):
            data = evaluate(cal, *batch, world, clean)
            run[name] = report(data)
            if name == "historical":
                assert run[name]["scores"][0]["counts"] == previous["scores"][-1]["counts"]
            results[name].append(data)
        runs.append(run)
        print(seed, [s["counts"] for s in run["fresh"]["scores"]], flush=True)
    merged = {k: combine(v) for k, v in results.items()}
    summary = {k: report(v) for k, v in merged.items()}
    summary.update(device=torch.cuda.get_device_name(), seeds=SEEDS, methods=METHODS, gates=GATES,
                   faults=FAULTS, threshold=ALARM, radius=RADIUS, dirs=DIRECTIONS, sites=SITES,
                   frames=FRAMES, runs=runs)
    demo = replay(7, summary)
    blob = json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    audit_errors(merged["historical"], [r["historicalSeed"] for r in runs])
    REPORT.write_text(blob, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
