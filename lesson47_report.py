"""第四十七课。按同一局的严格通过结果，区分救回的旧胜局、新损失和保留的增益。"""
from lesson46_report import evaluate, summary as tree_summary


def summary(world, data):
    report = tree_summary(world, data)
    results = evaluate(data)
    old, direct = results[:2]
    harmed = old["strict"] & ~direct["strict"]
    gained = ~old["strict"] & direct["strict"]

    # 旧策略自身的配对差值为零，三方比较仍按同一套规则计算。
    report["rows"][0].update(changed=0, changedByStep=[0, 0, 0], gainedHits=0, lostHits=0,
                             gainedStrict=0, lostStrict=0, gainedAvailable=0, lostAvailable=0)
    for row, result in zip(report["rows"], results, strict=True):
        changed = result["choice"] != old["choice"]
        first = changed & (changed.cumsum(1) == 1)
        passed = result["strict"]
        loss = old["strict"] & ~passed
        row.update(saved=int((harmed & passed).sum()), newLoss=int((loss & ~harmed).sum()),
                   keptGain=int((gained & passed).sum()), firstDiff=first.sum(0).tolist(),
                   lossAt=(first & loss[:, None]).sum(0).tolist())
    # 事后参照。用相同的期望改道次数，随机决定整局沿用旧策略或跟随直接改道。
    # 实际审查可在中途换策略，参照只表示减少改道数量本身的效果。
    count = report["rows"][1]["changed"]
    if count:
        for row in report["rows"]:
            rate = row["changed"]/count
            row["randomLost"] = rate*report["rows"][1]["lostStrict"]
            row["randomGained"] = rate*report["rows"][1]["gainedStrict"]
    return report
