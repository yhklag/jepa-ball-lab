"""第三十四课。先完成在线预测，再由独立评分代码载入环境和球场答案。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson28 import PRICE
from lesson31_eval import mean, paired
from lesson32_eval import matched_errors
import lesson33 as last
from lesson33_memory import WINDOW
import lesson33_world as old_world
from lesson34_audit import audit
from lesson34 import REPORT, replay
from lesson34_memory import METHODS, forecasts, run_methods
from lesson34_world import KINDS, ROUNDS, prepare

SEEDS = (340102, 341102, 342102)
BENCHES = 64


def detection(tape, log):
    drift = tape["kind"] == 2
    known = tape["kind"] == 0
    dx = tape["dx"]

    def score(alarm, prediction):
        return dict(drift=mean(alarm[drift]), falseRate=mean(alarm[known]),
                    mae=mean((prediction-dx)[drift].abs()), otherRate=mean(alarm[~drift]))

    # 同一误报数下比较，两条曲线都按分数排，平局按时间与台号。此项不能用于在线决策。
    def at_fixed_fp(scores):
        valid = (drift | known).clone()
        valid[:5] = False
        idx = scores[valid].argsort(descending=True, stable=True)
        noise = known[valid][idx].cumsum(0)
        budget = int(log["oldAlarm"][known].sum())
        return round(int((drift[valid][idx] & (noise <= budget)).sum())/int((drift & valid).sum()), 7)

    velocity = log["velocity"][drift]
    return dict(old=score(log["oldAlarm"], torch.zeros_like(dx)),
                still=score(log["stillAlarm"], log["stationary"]),
                trend=score(log["alarm"], log["estimate"]),
                direction=mean(velocity*tape["direction"][drift] > 0),
                alone=score(log["driftAlarm"], log["estimate"]),
                matchedOld=at_fixed_fp(log["oldScore"]), matchedTrend=at_fixed_fp(log["score"]),
                driftN=int(drift.sum()), knownN=int(known.sum()))


def splits(tape, cut, offer):
    age = tape["age"][offer]
    span = cut[offer]
    mixed = age+1 < WINDOW
    flag, keep = span < WINDOW, span >= 4
    # 保持相同的截取长度和拒收数，把决定随机分给其他候选，检验是否只因缩短窗口。
    rng = torch.Generator().manual_seed(340)
    placebo = []
    for _ in range(100):
        shuffled = span[torch.randperm(len(span), generator=rng)]
        placebo.append(int(((shuffled >= 4) & (age+1 < shuffled)).sum()))
    return dict(n=len(span), rawMixed=int(mixed.sum()), flagged=int(flag.sum()),
                recalled=int((mixed & flag).sum()), falseCount=int((~mixed & flag).sum()),
                kept=int(keep.sum()), remaining=int((keep & (age+1 < span)).sum()),
                rejectedMixed=int((mixed & ~keep).sum()), randomMixed=sum(placebo)/len(placebo))


@torch.no_grad()
def history(base, previous):
    """在上一课的原始三批数据上复现旧指标，并对同一批九轮写卡机会重做分段。"""
    parts = []
    for source in previous["runs"]:
        cal = source["cal"]
        data, tape = old_world.prepare(base, source["n"], source["seed"], "cuda", cal)
        old = last.run_methods(data, cal)
        log, f = forecasts(data, cal)
        assert torch.equal(old["alarm"], log["oldAlarm"])
        row = dict(kind=tape["kind"], dx=tape["dx"], age=tape["age"],
                   direction=(tape["dx"]-tape["dx"].roll(1, 0)).sign(),
                   cut=f["cut"], created=old["created"], **log)
        # 漂移段首轮的方向由生成器规定，不能跨段做差。
        row["direction"] = torch.where(tape["age"] == 0, -tape["dx"].sign(), row["direction"])
        parts.append({k: v.cpu() for k, v in row.items()})
    d = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
    check = detection(d, d)
    split = splits(d, d["cut"], d["created"] > 0)
    full = int((d["created"] == 8).any(0).sum())
    reuse = previous["reuse"]
    assert check["old"]["drift"] == previous["detection"]["byType"][1]
    assert split["n"] == reuse["created"] and split["rawMixed"] == reuse["created"]-reuse["pure"]
    assert full == reuse["full"]
    return dict(detection=check, split=split, full=full)


def report(d):
    audits = audit(d, d)
    truth, answer = d["truth"], d["answer"]
    p = d["post"][..., -1]
    correct, wait = answer == truth[..., None], answer == -1
    wrong = ~correct & ~wait
    matched = int((~wait).sum((0, 1)).min())
    forced = (p > .5) == truth[..., None]
    brier = (p-truth[..., None])**2
    late = slice(2*ROUNDS//3, None)
    # 中段热门环境以真实访问次数事后标记。每台末段都会再遇到全部十二种。
    middle = d["env"][ROUNDS//3:2*ROUNDS//3]
    hot = (middle.unsqueeze(-1) == torch.arange(12)).any(0)
    popular = hot.gather(1, d["env"][late].T).T
    scores = []
    for i in range(len(METHODS)):
        loss = d["loss"][..., i]
        scores.append(dict(loss=mean(loss), late=mean(loss[late]),
                           hot=mean(loss[late][popular]), cold=mean(loss[late][~popular]),
                           accuracy=mean(forced[late, :, i]), brier=mean(brier[late, :, i]),
                           answers=[int(x[..., i].sum()) for x in (correct, wrong, wait)],
                           matchedWrong=matched_errors(p[..., i].T, truth.T, matched),
                           total=6*PRICE*truth.numel(), audit=audits[i]))
    compare = {}
    for j, i in [(1, 0), (2, 1), (3, 2), (4, 3), (5, 3), (6, 3), (7, 3), (7, 6), (7, 2), (7, 0)]:
        def delta(values):
            return paired((values[late, :, j]-values[late, :, i]).T)
        compare[f"{j}-{i}"] = dict(loss=delta(d["loss"]), accuracy=delta(forced.float()),
                                   brier=delta(brier))
    # 使用相同的门控、临时和趋势预测，但始终不查八张长期卡。回答不会改变后续测量。
    fallback = d["fallbackLoss"][late, :, 1]
    off = (d["noCard"][late] > .5) == truth[late]
    shadow = dict(late=mean(fallback), accuracy=mean(off), brier=mean((d["noCard"][late]-truth[late])**2),
                  lossChange=paired((d["loss"][late, :, 7]-fallback).T),
                  accuracyChange=paired((forced[late, :, 7].float()-off.float()).T),
                  helped=int((~off & forced[late, :, 7]).sum()), hurt=int((off & ~forced[late, :, 7]).sum()))
    return dict(n=truth.shape[1], shadow=shadow, detection=detection(d, d), split=splits(d, d["cut"], d["offer"]),
                scores=scores, comparison=compare, matched=matched)


@torch.no_grad()
def batch(base, cal, seed, device="cuda", n=BENCHES):
    data, tape = prepare(base, n, seed, device, cal)
    log = run_methods(data, cal)
    assert data["hit"].shape == data["bits"].shape == (ROUNDS, n, 3)
    assert (data["design"].sort(-1).values.diff(dim=-1) > 0).all()
    assert torch.isfinite(log["loss"]).all() and torch.isfinite(log["post"]).all()
    assert ((log["post"] >= 0) & (log["post"] <= 1)).all()
    return {k: v.cpu() for k, v in {**log, **tape}.items()}


def evaluate_all():
    base = instruments("cuda")
    prev = json.loads(last.REPORT.read_text("utf8"))
    historical = history(base, prev)
    parts, runs = [], []
    for seed, source in zip(SEEDS, prev["runs"], strict=True):
        d = batch(base, source["cal"], seed)
        parts.append(d)
        result = report(d)
        print(seed, [s["late"] for s in result["scores"]], flush=True)
        runs.append(dict(seed=seed, cal=source["cal"], **result))
    pooled = {k: torch.cat([p[k] for p in parts], 1) for k in parts[0]}
    summary = dict(methods=METHODS, kinds=KINDS, device=torch.cuda.get_device_name(),
                   history=historical, runs=runs, rounds=ROUNDS, cal=runs[0]["cal"], **report(pooled))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
