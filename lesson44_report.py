"""第四十四课。按局评价选中的末推，按三条路线评价后悔预测。"""
import torch


def summary(world, outcomes, decisions):
    n = len(outcomes["kind"])
    actual = outcomes["regret"]
    zero = float(actual.abs().double().mean())
    # 相同开场的三条路线只存一份，组内每个选择都可按局号回查。
    audit = {key: outcomes[key].tolist() for key in ("kind", "hit", "strict")}
    audit.update(truth=outcomes["truth"][:, 0].tolist(), decisions=[])
    rows = []
    for i, d in enumerate(decisions):
        choice, predicted = d["choice"], d["regret"]
        idx = torch.arange(n), choice
        kind, hit, strict = (outcomes[key][idx] for key in ("kind", "hit", "strict"))
        correct = kind == outcomes["truth"][idx]
        counts = choice.bincount(minlength=3).tolist()
        row = dict(hits=int(hit.sum()), paused=int((kind == 4).sum()), correct=int(correct.sum()),
                   wrong=int(((kind >= 0) & ~correct).sum()), defer=int((kind < 0).sum()),
                   strictJoint=int(strict.sum()), strictHit=int((strict & hit).sum()),
                   stopped=counts[2], choiceCounts=counts, meanWeight=float(d["weight"].double().mean()),
                   meanReward=float(outcomes["reward"][idx].double().mean()),
                   meanRegret=float(actual[idx].double().mean()),
                   regretMAE=float((predicted-actual).abs().double().mean()), zeroMAE=zero)
        if i:
            row.update(changed=int((choice != last_choice).sum()),
                       gainedHits=int((hit & ~last_hit).sum()), lostHits=int((last_hit & ~hit).sum()),
                       gainedStrict=int((strict & ~last_strict).sum()), lostStrict=int((last_strict & ~strict).sum()))
        last_choice, last_hit, last_strict = choice, hit, strict
        rows.append(row)
        audit["decisions"].append(dict(choice=choice.tolist(), weight=d["weight"].tolist(), regret=predicted.tolist()))
    return dict(world=world, n=n, rows=rows, audit=audit)


def merge_all(stats, twin):
    """六类环境每局同权；严格通过、近速误报分别使用停顿题、配对匀速题分母。"""
    groups = [*stats, twin]
    sizes = [g["n"] for g in groups]
    n = sum(sizes)
    merged = []
    for i, rows in enumerate(zip(*(g["rows"] for g in groups), strict=True)):
        pause = stats[4]["rows"][i]
        out = dict(n=n, pauseN=stats[4]["n"], twinN=twin["n"], strictJoint=pause["strictJoint"],
                   strictHit=pause["strictHit"], falsePause=twin["rows"][i]["paused"])
        for key in ("hits", "correct", "wrong", "defer", "stopped"):
            out[key] = sum(r[key] for r in rows)
        for key in ("meanReward", "meanRegret", "regretMAE", "zeroMAE", "meanWeight"):
            out[key] = sum(r[key]*size for r, size in zip(rows, sizes, strict=True))/n
        merged.append(out)
    return merged
