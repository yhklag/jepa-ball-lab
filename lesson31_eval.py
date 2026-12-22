"""第三十一课 GPU 盲测。按独立设备计配对标准误，接线压力测试单独计费。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson30 import REPORT as LAST
from lesson31 import ALLOWANCE, METHODS, PRICE, REPORT, replay, run_methods
from lesson31_wiring import summarize
from lesson31_world import MAX_READS, ROUNDS, prepare
from lesson27 import instruments

SEEDS = (313102, 314102, 315102)
BENCHES = 256


def collect(logs, tape):
    def stack(key):
        return torch.stack([torch.stack([r[key] for r in log], 1) for log in logs]).cpu()

    reads = stack("count")
    fault = tape["fault"].cpu()
    answers = stack("answer")
    truth = tape["truth"].T.cpu()
    correct = answers == truth
    wait = answers == -1
    # 锁定完全相同的前三个比特，只统计后来真的加测过的局，量化第四、五读的作用。
    third = torch.stack([r["steps"][2]["post"][:, 0] for r in logs[3]], 1).cpu()
    provisional = torch.where((third - .5).abs() >= .38, (third > .5).long(), -1)
    before = torch.where(provisional < 0, 2, (provisional != truth).long())
    after = torch.where(wait[3], 2, (~correct[3]).long())
    forced = stack("forced")
    assert (forced <= (reads - ALLOWANCE).clamp_min(0)).all()
    alarm = stack("alarm")
    total = reads.cumsum(2)
    limit = torch.arange(1, reads.size(-1)+1) * ALLOWANCE
    assert (total <= limit).all() and reads.min() >= 2 and reads.max() <= MAX_READS
    assert (total[[0, 1, 3, 4], :, -1] == limit[-1]).all()
    assert (limit - total[3] <= MAX_READS - ALLOWANCE).all()
    return dict(fault=fault, change=3*before+after, reads=reads, hard=stack("hard"), forced=forced,
                alarm=alarm, correct=correct, wait=wait)


def mean(x):
    return round(float(x.double().mean()), 7)


def paired(x):
    # 一台设备的多局结果相关。先做台内平均，标准误以台为单位。
    per_device = x.double().mean(1)
    return dict(delta=mean(per_device), se=round(float(per_device.std() / len(per_device)**.5), 7))


def report(data):
    f = data["fault"]
    bad = f != 0
    a, c, w, counts = (data[k] for k in ("alarm", "correct", "wait", "reads"))
    wrong = ~(c | w)
    scores = []
    for i in range(len(METHODS)):
        detect = a[i, bad]
        extra = (counts[i] - ALLOWANCE).clamp_min(0)
        hard = data["hard"][i]
        scores.append(dict(
            detect=mean(detect), fpDetect=mean(a[i, f == 1]), fnDetect=mean(a[i, f == 2]),
            early=mean(detect[:, :4]), late=mean(detect[:, -4:]), falseAlarm=mean(a[i, ~bad]),
            alarms=[int(detect.sum()), int(a[i, ~bad].sum())],
            correct=mean(c[i]), wrong=mean(wrong[i]), wait=mean(w[i]), answered=mean(c[i][~w[i]]),
            answers=[int(x[i].sum()) for x in (c, wrong, w)],
            cost=mean(counts[i]*PRICE), total=int(counts[i].sum())*PRICE,
            hard=int(hard.sum()), extra=int(extra.sum()), hardExtra=int(extra[hard].sum()),
            forced=int(data["forced"][i].sum()), saved=int((counts[i] < ALLOWANCE).sum()),
            histogram=[int((counts[i] == j).sum()) for j in range(2, MAX_READS+1)],
            curve=[mean(col) for col in detect.T]))
    diff = {}
    for name, x, y in (("memory", 1, 0), ("transfer", 3, 1), ("limit", 3, 4)):
        diff[name] = {k: paired(v[x].float() - v[y].float()) for k, v in (
            ("detect", a[:, bad]), ("falseAlarm", a[:, ~bad]), ("correct", c),
            ("wrong", wrong), ("wait", w))}
    changes = {}
    for label, mask in (("all", counts[3] > ALLOWANCE),
                        ("voluntary", (counts[3] > ALLOWANCE) & (data["forced"][3] == 0))):
        changes[label] = torch.bincount(data["change"][mask], minlength=9).view(3, 3).tolist()
    return dict(n=len(f), types=torch.bincount(f, minlength=3).tolist(), scores=scores,
                paired=diff, afterThree=changes)


@torch.no_grad()
def batch(base, cal, seed, n=BENCHES):
    data, tape = prepare(base, n, seed, "cuda", cal)
    return collect(run_methods(data, tape), tape)


def evaluate_all():
    base = instruments("cuda")
    previous = json.loads(LAST.read_text("utf8"))
    runs, parts = [], []
    for source, seed in zip(previous["runs"], SEEDS, strict=True):
        data = batch(base, source["cal"], seed)
        parts.append(data)
        runs.append(dict(seed=seed, cal=source["cal"], **report(data)))
        print(seed, runs[-1]["types"], [s["answers"] for s in runs[-1]["scores"]], flush=True)
    pooled = {k: torch.cat([p[k] for p in parts], 0 if k in ("fault", "change") else 1)
              for k in parts[0]}
    summary = dict(device=torch.cuda.get_device_name(), rounds=ROUNDS, methods=METHODS,
                   runs=runs, cal=runs[0]["cal"], **report(pooled), wiring=summarize(31009, "cuda"))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
