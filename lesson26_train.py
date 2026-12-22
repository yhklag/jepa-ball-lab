"""第二十六课。复现上课误报，再用新留出的配对试题检验三项假设。"""
import json

import torch

import lesson25_train as training
from lesson26 import (BUDGET, METHODS, ROUNDS, RUNS, SCENES, TRIALS, challenge, diagnose,
                      frozen_encoder, frozen_gru, replay)

TEST = training.TEST
SEEDS = training.SEEDS
TEST_SEED = 264001


def avg(x):
    return round(float(x.float().mean()), 7)


def delay(events, onset):
    ok = events.any(1)
    if not ok.any():
        return None
    return avg((events.long().argmax(1) + 2 - onset)[ok])


def reference(d):
    first = d["old"][0] & (d["old"][0].long().cumsum(1) == 1)
    residual = first & d["residual"][0]
    return dict(total=len(first), old=int(first.sum()), residual=int(residual.sum()),
                frequency=int((first & ~residual).sum()), new=int(d["alarm"][0].any(1).sum()),
                proposed=int(d["pending"][0].any(1).sum()))


def diagnosis_scores(a, first):
    rows = []
    for i in range(len(SCENES)):
        start = first if i else torch.ones_like(first)
        mask = torch.arange(1, ROUNDS + 1) >= start[:, None]
        old, new = a["old"][i], a["alarm"][i]
        correct = a["label"][i] == i
        rows.append(dict(old=avg((old & mask).any(1)), new=avg((new & mask).any(1)),
                         oldEarly=avg((old & ~mask).any(1)), newEarly=avg((new & ~mask).any(1)),
                         correct=avg(correct[:, -1]), accuracy=avg(correct[mask]),
                         confusion=[avg(a["label"][i, :, -1] == j) for j in range(len(SCENES))],
                         oldDelay=delay(old & mask, start) if i == 3 else None,
                         delay=delay(new & mask, start) if i == 3 else None,
                         raw=avg(a["rawError"][i][mask]), fixed=avg(a["fixedError"][i][mask])))
    return rows


def challenge_scores(b, real):
    truth = real[:, None] == torch.tensor([7, 9])
    alive = b["post"][:, :, -1, 2:] > 0
    true_kept = (alive & truth).any(-1)
    false_rejected = (~alive & ~truth).any(-1)
    success = true_kept & false_rejected
    rows = []
    for i in range(len(METHODS)):
        wrong = (b["removed"][i] & truth[:, None]).any(2)
        drop = (b["removed"][i] & ~truth[:, None]).any(2)
        units = b["action"][i] % 3 + 1
        assert (units.sum(1) == 2 * TRIALS).all()
        rows.append(dict(reject=avg(false_rejected[i]), keep=avg(true_kept[i]), both=avg(success[i]),
                         loss=avg(b["loss"][i]), tail=avg(b["loss"][i, :, -8:]),
                         shadow=avg(b["shadowLoss"][i]), shadowTail=avg(b["shadowLoss"][i, :, -8:]),
                         delay=delay(drop, 1), everWrong=avg(wrong.any(1)),
                         recovered=avg(wrong.any(1) & true_kept[i])))
    return rows, success


def assess(enc, net, model):
    def collect(task, seed):
        data, labels, _ = task(enc, net, model, TEST, seed, "cuda")
        return {k: v.cpu() for k, v in data.items()}, labels.cpu()

    baseline, _ = collect(diagnose, training.TEST_SEED)
    a, first = collect(diagnose, TEST_SEED)
    b, real = collect(challenge, TEST_SEED)
    return baseline, a, first, b, real


def summarize(results):
    old, a, first, b, real = results
    rows, success = challenge_scores(b, real)
    return dict(baseline=reference(old), diagnosis=diagnosis_scores(a, first), challenge=rows), success


def train():
    enc, net = frozen_encoder()[0].cuda(), frozen_gru().cuda()
    data = training.training_set(enc, net, "cuda")
    prior = json.loads((RUNS / "lesson25.json").read_text("utf8"))
    results, runs = [], []
    for i, seed in enumerate(SEEDS):
        model = training.fit(data, seed)
        result = assess(enc, net, model)
        row, _ = summarize(result)
        expected = round(TEST * prior["runs"][i][0][-1]["alarm"])
        if row["baseline"]["old"] != expected:
            raise ValueError(f"原始报警数未复现，实际 {row['baseline']['old']}，预期 {expected}")
        print(seed, row["baseline"], [r["both"] for r in row["challenge"]], flush=True)
        results.append(result)
        runs.append(dict(row, seed=seed))
    pooled = []
    for parts in zip(*results):
        if isinstance(parts[0], dict):
            pooled.append({k: torch.cat([p[k] for p in parts], 1) for k in parts[0]})
        else:
            pooled.append(torch.cat(parts))
    stats, success = summarize(pooled)
    pairs = []
    for i, j in ((1, 2), (3, 4), (4, 5)):
        # 同一开场先对三个模型取均值，再以开场为单位估计配对差的标准误。
        diff = (success[j].float() - success[i].float()).view(len(SEEDS), TEST).mean(0)
        pairs.append(dict(control=i, treatment=j, delta=avg(diff), se=float(diff.std() / TEST ** .5)))
    report = dict(device=torch.cuda.get_device_name(), seeds=SEEDS, n=TEST, testSeed=TEST_SEED,
                  baseline=stats["baseline"], runs=runs,
                  diagnosis=dict(scenarios=SCENES, rounds=ROUNDS, scores=stats["diagnosis"]),
                  challenge=dict(methods=METHODS, rounds=TRIALS, budget=BUDGET, pairs=pairs,
                                 scores=stats["challenge"]))
    demo = replay(7, report)
    blob = json.dumps(demo, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (RUNS / "lesson26.json").write_text(blob, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with training.precise_gpu():
        train()
