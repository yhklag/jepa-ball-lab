"""第三十课。逐局复算旧基线，与另留的盲测、隐藏接线实验分开记账。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson21_world import DIRECTIONS
from lesson27 import instruments
from lesson28_world import FRAMES, RADIUS, SITES, scenes
from lesson29 import REPORT as OLD
from lesson29_eval import N, avg, evaluate
from lesson29_world import FAULTS
from lesson30 import (FALSE, FEE, METHODS, MISS, PRICE, REPORT, WAIT,
                      candidates, run_methods)
from lesson30_wiring import summarize
from lesson30_world import GATES, hidden

SEEDS = (300102, 301102, 302102)


def collect(logs, tape, original=None):
    state = tape["state"][:, 0].repeat_interleave(2)
    fault = state != 0
    truth = torch.arange(len(state), device=state.device) % 2
    results = []
    for steps, ans, alarm, _ in logs:
        count = sum(s["live"].long() for s in steps)
        checks = sum((s["live"] & (s["gate"] == 0)).long() for s in steps[1:])
        wrong = (ans >= 0) & (ans != truth)
        loss = (wrong.float() + WAIT * (ans < 0) + MISS * (fault & ~alarm) +
                FALSE * (~fault & alarm) + FEE * count)
        results.append(dict(loss=loss, count=count, cal=checks, correct=ans == truth, wrong=wrong,
                            wait=ans < 0, alarm=alarm, risk=steps[-1]["post"][:, 3]))
    data = {k: torch.stack([x[k] for x in results]).cpu() for k in results[0]}
    data["state"] = state.cpu()
    if original is not None:
        data["oldRisk"] = original["risk"][-1]
        data["checked"] = original["checked"][-1]
        assert torch.equal(data["state"], original["fault"])
    return data


def combine(parts):
    return {k: torch.cat([p[k] for p in parts], -1) for k in parts[0]}


def report(data):
    fault = data["state"] != 0
    old = None
    if "checked" in data:
        mask = data["checked"]
        alarm = data["oldRisk"] >= .60
        old = dict(n=int((fault & mask).sum()), detect=avg(alarm[fault & mask]),
                   falseAlarm=avg(alarm[mask & ~fault]), normal=int((mask & ~fault).sum()))
    scores = []
    for i in range(len(METHODS)):
        right, bad, wait = data["correct"][i], data["wrong"][i], data["wait"][i]
        a, cal, count = data["alarm"][i], data["cal"][i], data["count"][i]
        loss = data["loss"][i]
        diff = (loss - data["loss"][3]).reshape(-1, 2).mean(1)
        scores.append(dict(correct=avg(right), wrong=avg(bad), abstain=avg(wait),
                           counts=[int(t.sum()) for t in (right, bad, wait)], answered=avg(right[~wait]),
                           alarmCounts=[int((a & fault).sum()), int((a & ~fault).sum())],
                           detect=avg(a[fault]), falseAlarm=avg(a[~fault]),
                           matched=avg(a[fault & mask]) if old else None,
                           matchedFalse=avg(a[~fault & mask]) if old else None,
                           cost=avg(PRICE * count), calibrate=avg(cal > 0), early=avg(count < 3),
                           checkCounts=[int((cal == n).sum()) for n in range(3)],
                           earlyAccept=int(((count < 3) & ~wait).sum()),
                           earlyWait=int(((count < 3) & wait).sum()),
                           brier=avg((data["risk"][i] - fault.float()).square()),
                           loss=avg(loss), vsFullSE=float(diff.std() / len(diff)**.5)))
    by_fault = []
    for i in range(len(FAULTS)):
        subset = data["state"] == i
        by_fault.append(dict(n=int(subset.sum()), detect=[avg(a[subset]) for a in data["alarm"]]))
    return dict(n=len(fault), broken=int(fault.sum()), scores=scores, old=old, byFault=by_fault)


@torch.no_grad()
def batch(base, cal, seed, old=False):
    opening = scenes(base, N, seed, "cuda")
    ref = evaluate(cal, *opening, seed, False) if old else None
    tape = hidden(opening[1], seed)
    c = candidates(opening[0], cal)
    return collect(run_methods(c, tape), tape, ref)


def evaluate_all():
    from lesson30 import replay
    base = instruments("cuda")
    previous = json.loads(OLD.read_text("utf8"))
    history, fresh, runs = [], [], []
    for row, seed in zip(previous["runs"], SEEDS, strict=True):
        cal = row["cal"]
        history.append(batch(base, cal, row["freshSeed"], True))
        fresh.append(batch(base, cal, seed))
        runs.append(dict(seed=seed, historicalSeed=row["freshSeed"], cal=cal,
                         historical=report(history[-1]), fresh=report(fresh[-1])))
        print(seed, runs[-1]["fresh"]["scores"][-1], flush=True)
    historical = report(combine(history))
    assert historical["old"]["n"] == 1152 and historical["old"]["detect"] == .265625
    summary = dict(device=torch.cuda.get_device_name(), dirs=DIRECTIONS, sites=SITES, frames=FRAMES,
                   gates=GATES, faults=FAULTS, methods=METHODS, radius=RADIUS, historical=historical,
                   fresh=report(combine(fresh)), runs=runs, wiring=summarize(runs[0]["cal"], 30009, "cuda"))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
