"""第四十九课。固定首推，区分物理上有路可走和末推策略实际能走通。"""
import torch

from lesson46_report import evaluate, summary as tree_summary


def _robust_counts(data, group):
    # 换第二推后，末推必须跟随该组在新前缀下的决定。
    last = data["c2"][..., group].long()
    passed = data["strict"].gather(-1, last[..., None]).squeeze(-1)
    return (passed & data["unique1"]).sum(-1)


def options(data):
    """按每种首推分别计数。相同动作和时刻只算一次，可纠错条数采用最后一组的末推。"""
    viable = (data["strict"].any(-1) & data["unique1"]).sum(-1)
    return viable, _robust_counts(data, -1)


def summary(world, data):
    report = tree_summary(world, data)
    report["audit"]["unique1"] = data["unique1"].tolist()
    report["rows"][0].update(changed=0, changedByStep=[0, 0, 0], gainedHits=0, lostHits=0,
                             gainedStrict=0, lostStrict=0, gainedAvailable=0, lostAvailable=0)
    results = evaluate(data)
    old, previous = results[:2]
    viable, robust = options(data)
    available = data["strict"].any(dim=(2, 3))
    ids = torch.arange(report["n"])
    for i, (row, result) in enumerate(zip(report["rows"], results, strict=True)):
        first = result["choice"][:, 0]
        counts = robust if i == len(results)-1 else _robust_counts(data, i)
        changed = result["choice"] != old["choice"]
        first_diff = changed & (changed.cumsum(1) == 1)
        passed = result["strict"]
        lost = old["strict"] & ~passed
        gained = passed & ~previous["strict"]
        row.update(firstAvailable=int(available[ids, first].sum()),
                   multiple=int((viable[ids, first] >= 2).sum()),
                   robust=int((counts[ids, first] >= 2).sum()), both=row["strictHit"],
                   lossAt=(first_diff & lost[:, None]).sum(0).tolist(),
                   gainedVsPrevious=int(gained.sum()), lostVsPrevious=int((previous["strict"] & ~passed).sum()),
                   repaired=int((old["strict"] & gained).sum()), fresh=int((previous["strict"] & lost).sum()))
    return report
