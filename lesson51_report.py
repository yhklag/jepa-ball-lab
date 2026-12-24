"""第五十一课。分别统计主动生成、实际采纳，以及相对只允许两位控制器时的严格得失。"""


def _counts(d, group, branch, subset):
    passed = d["strict"][subset, branch, group]
    hit = d["hit"][subset, branch, group]
    kind = d["kind"][subset, branch, group]
    # 得失对照同一干扰下的第50课，保留数对照本组的正常执行。
    reference = d["strict"][subset, branch, 0]
    clean = d["strict"][subset, 0, group]
    return dict(n=len(passed), strict=int(passed.sum()), hits=int(hit.sum()), paused=int((kind == 4).sum()),
                defer=int((kind < 0).sum()), gained=int((passed & ~reference).sum()),
                lost=int((~passed & reference).sum()), both=int((passed & hit).sum()),
                retained=int((passed & clean).sum()), baseWins=int(clean.sum()))


def summary(world, d):
    clean = d["strict"][:, 0]
    rows = []
    for i, passed in enumerate(clean.unbind(1)):
        rows.append(dict(
            clean=_counts(d, i, 0, slice(None)),
            shock=_counts(d, i, 1, d["fault"] != 0),
            byFault=[_counts(d, i, 1, d["fault"] == f) for f in (1, 2, 3)],
            loss45=int((d["old"] & ~passed).sum()), gain45=int((~d["old"] & passed).sum()),
            opens=int(d["opens"][:, i].sum()), weak=int(d["weak"][:, i].sum()),
            generated=int(d["generated"][:, i].sum()), third=int((d["choice"][:, i] == 2).sum()),
            thirdGain=0, thirdLoss=0))
    rows[-1].update(thirdGain=int((clean[:, -1] & ~clean[:, -2]).sum()),
                    thirdLoss=int((~clean[:, -1] & clean[:, -2]).sum()))
    keys = ("truth", "fault", "old", "strict", "hit", "kind", "opens", "weak", "generated", "choice")
    return dict(world=world, n=len(clean), rows=rows, audit={k: d[k].tolist() for k in keys})
