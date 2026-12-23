"""第四十八课。以两套原策略的共同成败为参照，逐局复核切换策略的得失。"""
from lesson46_report import evaluate, summary as tree_summary


def summary(world, data):
    report = tree_summary(world, data)
    results = evaluate(data)
    old, direct, review = (r["strict"] for r in results[:3])
    both_won = old & direct
    both_lost = ~old & ~direct
    broken_before = both_won & ~review
    rescued_before = both_lost & review

    report["rows"][0].update(changed=0, changedByStep=[0, 0, 0], gainedHits=0, lostHits=0,
                             gainedStrict=0, lostStrict=0, gainedAvailable=0, lostAvailable=0)
    for row, result in zip(report["rows"], results, strict=True):
        passed = result["strict"]
        broken = both_won & ~passed
        row.update(bothWon=int(both_won.sum()), bothLost=int(both_lost.sum()),
                   broken=int(broken.sum()), rescued=int((both_lost & passed).sum()),
                   fixed=int((broken_before & passed).sum()), fresh=int((broken & review).sum()),
                   kept=int((rescued_before & passed).sum()))
    return report
