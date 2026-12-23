"""第四十五课。第二推的机会、最终兑现与重后悔按同一开场配对。"""
import torch


def summary(world, y, decisions):
    n = len(y["kind"])
    severe = y["regret"] >= .70
    rows = []
    for i, d in enumerate(decisions):
        choice = d["choice"]
        idx = torch.arange(n), choice
        kind, hit, strict, available = (y[k][idx] for k in ("kind", "hit", "strict", "available"))
        correct = kind == y["truth"][idx]
        bad = severe[idx]
        # 后悔只计实际选择；风险预测用全部三条路线，防止只评价模型愿意选的路线。
        row = dict(hits=int(hit.sum()), paused=int((kind == 4).sum()), correct=int(correct.sum()),
                   wrong=int(((kind >= 0) & ~correct).sum()), defer=int((kind < 0).sum()),
                   strictJoint=int(strict.sum()), strictHit=int((strict & hit).sum()),
                   available=int(available.sum()), missed=int(available.sum()-strict.sum()),
                   severe=int(bad.sum()), meanRegret=float(y["regret"][idx].double().mean()),
                   riskBrier=float((d["risk"].double()-severe.double()).square().mean()),
                   choiceCounts=choice.bincount(minlength=3).tolist(),
                   optionCounts=y["count"][idx].long().bincount(minlength=4).tolist())
        if i:
            row.update(changed=int((choice != old_choice).sum()),
                       gainedHits=int((hit & ~old_hit).sum()), lostHits=int((~hit & old_hit).sum()),
                       gainedStrict=int((strict & ~old_strict).sum()), lostStrict=int((~strict & old_strict).sum()),
                       gainedAvailable=int((available & ~old_available).sum()),
                       lostAvailable=int((~available & old_available).sum()),
                       addedSevere=int((bad & ~old_bad).sum()), avoidedSevere=int((~bad & old_bad).sum()))
        old_choice, old_hit, old_strict, old_available, old_bad = choice, hit, strict, available, bad
        rows.append(row)

    # 复核时各策略按相同局号读取真实结果。公共预测只保存一次，两种风险头各保存一次。
    audit = {k: v.tolist() for k, v in y.items()}
    predictions = {k: decisions[2][k].tolist() for k in ("evidence", "hit", "options")}
    predictions["risk"] = [d["risk"].tolist() for d in decisions[2:]]
    audit.update(choice=[d["choice"].tolist() for d in decisions], predictions=predictions)
    return dict(world=world, n=n, rows=rows, audit=audit)
