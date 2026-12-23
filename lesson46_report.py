"""第四十六课。只改一推，后续按照新前缀重新决策，用最终得分衡量这一步的贡献。"""
import torch


def evaluate(data):
    scores = .85*data["strict"].float()+.15*data["hit"].float()
    ids = torch.arange(len(scores))
    results = []
    for i in range(data["c0"].size(-1)):
        first = data["c0"][:, i].long()
        second = data["c1"][:, :, i].long()
        last = data["c2"][:, :, :, i].long()
        b = second[ids, first]
        c = last[ids, first, b]
        idx = ids, first, b, c
        score = scores[idx]

        # 从末推往回收拢。每个前缀用本策略在该分支的实际选择，不取事后最高分。
        after_two = scores.gather(3, last[..., None]).squeeze(3)
        after_one = after_two.gather(2, second[..., None]).squeeze(2)
        alternatives = [after_one, after_two[ids, first], scores[ids, first, b]]
        # 所选项与自身的分差恰为零；除数只计其他同级动作。
        credit = torch.stack([(score[:, None]-a).sum(1)/(a.size(1)-1) for a in alternatives], 1)
        results.append(dict(choice=torch.stack([first, b, c], 1), credit=credit, alternatives=alternatives,
                            kind=data["kind"][idx], strict=data["strict"][idx], hit=data["hit"][idx],
                            available=data["strict"][ids, first, b].any(1), score=score,
                            same16=data["same"][ids, first]))
    return results


def summary(world, data):
    rows = []
    for i, r in enumerate(evaluate(data)):
        kind, hit, strict, available = r["kind"], r["hit"], r["strict"], r["available"]
        correct = kind == data["truth"]
        # 超过兄弟动作的均分，仍可能有单条更优的路线。
        avoidable = [int((a.amax(1) > r["score"]).sum()) for a in r["alternatives"]]
        row = dict(hits=int(hit.sum()), paused=int((kind == 4).sum()), correct=int(correct.sum()),
                   wrong=int(((kind >= 0) & ~correct).sum()), defer=int((kind < 0).sum()),
                   strictJoint=int(strict.sum()), strictHit=int((strict & hit).sum()),
                   available=int(available.sum()), missed=int((available & ~strict).sum()),
                   same16=int(r["same16"].sum()), meanScore=float(r["score"].double().mean()),
                   meanCredit=r["credit"].double().mean(0).tolist(), avoidable=avoidable)
        if i:
            changed = r["choice"] != old["choice"]
            row.update(changed=int(changed.any(1).sum()), changedByStep=changed.sum(0).tolist(),
                       gainedHits=int((hit & ~old["hit"]).sum()), lostHits=int((~hit & old["hit"]).sum()),
                       gainedStrict=int((strict & ~old["strict"]).sum()),
                       lostStrict=int((~strict & old["strict"]).sum()),
                       gainedAvailable=int((available & ~old["available"]).sum()),
                       lostAvailable=int((~available & old["available"]).sum()))
        rows.append(row)
        if not i:
            old = r
    audit = {k: data[k].tolist() for k in ("kind", "strict", "hit", "truth", "same", "c0", "c1", "c2")}
    return dict(world=world, n=len(data["truth"]), rows=rows, audit=audit)
