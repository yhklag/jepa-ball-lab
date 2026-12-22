"""第三十五课。预先固定末段必答主指标。按装置做配对，不把连续帧当成独立实验。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson28 import PRICE
from lesson31_eval import mean, paired
from lesson32_eval import matched_errors
import lesson34 as previous
from lesson34_world import KINDS, ROUNDS, prepare
from lesson35 import METHODS, REPORT, replay, run_methods
from lesson35_audit import audit

SEEDS = (350102, 351102, 352102)
BENCHES = 64
LATE = slice(2*ROUNDS//3, None)


def first_split(d, treatment, forced):
    """每台仅取首次拆分，和其孪生组比较随后的十二局，含腾位造成的损失。"""
    baseline = treatment-1
    events = d["action"][..., treatment] == 6
    start = events.long().argmax(0)
    valid = events.any(0) & (start+12 < len(events))
    rig = valid.nonzero().flatten()
    before = torch.arange(len(events))[:, None] <= start
    before |= ~events.any(0)
    # 首次拆开以前策略必须做出完全相同的概率预测，拆卡当轮也不计入改善。
    assert torch.equal(d["post"][..., treatment, :][before], d["post"][..., baseline, :][before])
    time = start[rig, None] + torch.arange(1, 13)
    left, right = (forced[time, rig[:, None], j] for j in (treatment, baseline))
    diff = left.float()-right.float()
    return dict(devices=len(rig), helped=int((left & ~right).sum()), hurt=int((right & ~left).sum()),
                diff=paired(diff) if len(rig) > 1 else None)


def report(d):
    stats, _ = audit(d["env"], d)
    truth, answer = d["truth"], d["answer"]
    p = d["post"][..., -1]
    forced = (p > .5) == truth[..., None]
    brier = (p-truth[..., None])**2
    correct, wait = answer == truth[..., None], answer == -1
    wrong = ~correct & ~wait
    matched = int((~wait).sum((0, 1)).min())
    scores = []
    for i in range(len(METHODS)):
        scores.append(dict(accuracy=mean(forced[LATE, :, i]), hits=int(forced[LATE, :, i].sum()),
                           brier=mean(brier[LATE, :, i]), late=mean(d["loss"][LATE, :, i]),
                           answers=[int(x[..., i].sum()) for x in (correct, wrong, wait)],
                           matchedWrong=matched_errors(p[..., i].T, truth.T, matched),
                           total=6*PRICE*truth.numel(), stats=stats[i]))
    compare = {}
    for j, i in [(3, 2), (4, 3), (4, 2), (5, 4), (6, 4), (7, 5), (7, 6), (7, 4), (7, 1), (7, 0)]:
        def delta(x):
            return paired((x[LATE, :, j]-x[LATE, :, i]).T)
        a, b = forced[LATE, :, j], forced[LATE, :, i]
        compare[f"{j}-{i}"] = dict(accuracy=delta(forced.float()), brier=delta(brier),
                                   loss=delta(d["loss"]), helped=int((a & ~b).sum()),
                                   hurt=int((b & ~a).sum()))
    off = (d["fallback"][LATE] > .5) == truth[LATE]
    first = {str(j): first_split(d, j, forced) for j in (5, 7)}
    return dict(n=truth.size(1), lateN=truth[LATE].numel(), scores=scores, matched=matched,
                noCard=mean(off), comparison=compare, first=first)


@torch.no_grad()
def batch(base, cal, seed, device="cuda", n=BENCHES):
    data, tape = prepare(base, n, seed, device, cal)
    # 回调只能在预测冻结之后，按实际顺序每轮消费一个已结算结果。
    results = iter(tape["truth"].unbind())
    log = run_methods(data, cal, lambda t: next(results))
    assert next(results, None) is None
    assert data["hit"].shape == data["bits"].shape == (ROUNDS, n, 3)
    assert (data["design"].sort(-1).values.diff(dim=-1) > 0).all()
    assert torch.isfinite(log["loss"]).all() and torch.isfinite(log["margin"]).all()
    assert ((log["post"] >= 0) & (log["post"] <= 1)).all()
    return {k: v.cpu() for k, v in dict(log, env=tape["env"], truth=tape["truth"]).items()}


def evaluate_all():
    base = instruments("cuda")
    prev = json.loads(previous.REPORT.read_text("utf8"))
    audit34 = prev["scores"][7]["audit"]
    history = dict(merges=audit34["merged"], mixed=audit34["mixedMerges"])
    parts, runs = [], []
    for seed, source in zip(SEEDS, prev["runs"], strict=True):
        d = batch(base, source["cal"], seed)
        parts.append(d)
        result = report(d)
        print(seed, [s["hits"] for s in result["scores"]], flush=True)
        runs.append(dict(seed=seed, cal=source["cal"], **result))
    pooled = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
    summary = dict(methods=METHODS, kinds=KINDS, device=torch.cuda.get_device_name(),
                   history=history, runs=runs, rounds=ROUNDS, cal=runs[0]["cal"], **report(pooled))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
