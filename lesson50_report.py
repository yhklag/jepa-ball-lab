"""第五十课。第二推在故障前选定，比较同一局正常和受扰后各自的末推结果。"""
import torch


def evaluate(data):
    ids = torch.arange(len(data["truth"]), device=data["mid"].device)[:, None]
    branch = torch.arange(2, device=ids.device)
    results = []
    for i, mid in enumerate(data["mid"].long().unbind(1)):
        prefix = ids, branch, mid[:, None]
        tail = data["tail"][..., i][prefix].long()
        idx = (*prefix, tail)
        results.append(dict(mid=mid, tail=tail, strict=data["strict"][idx], hit=data["hit"][idx],
                            kind=data["kind"][idx], available=data["strict"][prefix].any(-1)))
    return results


def _counts(result, baseline, branch, subset):
    passed = result["strict"][subset, branch]
    hit = result["hit"][subset, branch]
    kind = result["kind"][subset, branch]
    reference = baseline["strict"][subset, branch]
    clean = result["strict"][subset, 0]
    return dict(n=len(passed), strict=int(passed.sum()), hits=int(hit.sum()), paused=int((kind == 4).sum()),
                defer=int((kind < 0).sum()), available=int(result["available"][subset, branch].sum()),
                gained=int((passed & ~reference).sum()), lost=int((~passed & reference).sum()),
                both=int((passed & hit).sum()), retained=int((passed & clean).sum()), baseWins=int(clean.sum()))


def summary(world, data):
    results = evaluate(data)
    baseline = results[0]
    rows = []
    for i, result in enumerate(results):
        clean = result["strict"][:, 0]
        rows.append(dict(
            clean=_counts(result, baseline, 0, slice(None)),
            shock=_counts(result, baseline, 1, slice(None)),
            byFault=[_counts(result, baseline, 1, data["fault"] == f) for f in (1, 2, 3)],
            loss45=int((data["old"] & ~clean).sum()), gain45=int((~data["old"] & clean).sum()),
            swaps=int((data["owner"][:, i] != data["owner"][:, 0]).sum()),
            changes=int((result["mid"] != baseline["mid"]).sum())))
    keys = ("truth", "fault", "first", "old", "strict", "hit", "kind", "mid", "tail", "owner")
    return dict(world=world, n=len(data["truth"]), rows=rows, audit={k: data[k].tolist() for k in keys})
