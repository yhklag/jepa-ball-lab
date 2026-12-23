"""第四十一课。先锁定 80 帧的动作与判断，再由裁判替换物理规律。"""
import json
from contextlib import closing

import torch

import lesson40 as previous
from lesson36_world import LIMIT
from lesson39_eval import teams
from lesson40_eval import SEEDS as OLD
from lesson40_plan import GPU as previous_gpu
from lesson41 import (POLICIES, REPORT, WORLDS, counterfactual, exam, move, play, refuted,
                      run_experiment, uniform)
from lesson41_plan import GPU

SEEDS = (41101, 41102, 41103)
N = 128


def grid_check(op, wall, r):
    """固定开场和已执行的冲量，换成双向 68 档匀速。只要有一档轨迹相同就无法排除。"""
    speed = torch.arange(62, 96)/1000
    speeds = torch.cat([-speed, speed])
    alt = uniform(wall)[:, None].repeat(1, len(speeds), 1)
    alt[..., 3] = speeds
    p, v = (x[:, None] for x in op[:2])
    same = torch.ones(alt.shape[:2], dtype=torch.bool)
    for s, count in zip(r["steps"], (16, 32, 32), strict=True):
        start = s["decided"]
        path, v, _ = move(p, v, alt, start, count, s["action"][:, None], s["at"][:, None]-start)
        same &= (path-r["path"][:, None, start:start+count]).abs().amax((2, 3)) <= 1e-5
        p = path[:, :, -1]
    return ~same.any(1)


def check_history(m, op, wall, gpu):
    r = previous.play(m, op, wall, 4, gpu)
    alt = uniform(wall)
    # 重现原记录中保留停顿段的错误对照，绝不把它用作本课匀速题。
    bug = alt.clone()
    bug[:, 4:] = wall[:, 4:]
    ok = r["kind"] == 4
    return dict(old=ok, same=ok & (counterfactual(op, bug, r)[1] == 0),
                corrected=ok & (counterfactual(op, alt, r)[1] == 0), first=r["path"][:, :16])


def record(op, wall, r, world):
    n = len(wall)
    true = torch.full((n,), world)
    if world == 5:
        true = torch.where(wall[:, 3] > 0, 2, 1)
    step = r["steps"][-1]
    assert r["path"].size(1) == 80 and (r["frames"] == 80).all()
    used = torch.zeros(n, dtype=torch.long)
    for s in r["steps"]:
        power = s["action"].norm(dim=-1)
        assert power.max() <= LIMIT+1e-5 and s["at"].max() < 80
        used += power > 1e-6
    assert used.max() <= 3
    same = torch.zeros(n, dtype=torch.long)
    strict = same.bool()
    if world == 4:
        _, same = counterfactual(op, uniform(wall), r)
        strict = (same > 0) & grid_check(op, wall, r)
    return dict(kind=r["kind"], truth=true, hit=r["hit"], used=used, diff=same, strict=strict,
                challenge=step["challenge"], refuted=refuted(r), lead=step["target"],
                early=r["reads"][1]["prob"][:, 4], end=r["reads"][2]["prob"][:, 4],
                encounters=r["reads"][-1]["encounters"], located=r["reads"][-1]["located"])


def batch(m, op, wall, world, gpu, before=None):
    rows = []
    for i in range(len(POLICIES)):
        r = play(m, op, wall, i, gpu)
        if i == 0:
            first = r["path"][:, :16]
        assert torch.equal(first, r["path"][:, :16])
        if i == 2:
            middle = r["path"][:, :48]
        if i == 3:
            assert torch.equal(middle, r["path"][:, :48])
        row = record(op, wall, r, world)
        if before:
            assert torch.equal(first, before["first"])
            row.update({k: before[k] for k in ("old", "same", "corrected")})
        rows.append(row)
    return rows


def join(parts):
    return [{k: torch.cat([item[k] for item in rows]) for k in rows[0]}
            for rows in zip(*parts, strict=True)]


def summary(group, world, twin=None):
    rows = []
    for i, r in enumerate(group):
        kind, truth = r["kind"], r["truth"]
        yes = kind == 4
        correct = kind == truth
        split = r["diff"] > 0
        proven = yes & split
        changed = r["refuted"]
        out = dict(hits=int(r["hit"].sum()), pushes=int(r["used"].sum()), correct=int(correct.sum()),
                   paused=int(yes.sum()), defer=int((kind < 0).sum()), changed=int(split.sum()),
                   supported=int(proven.sum()), strict=int((r["strict"] & yes).sum()),
                   challenges=int(r["challenge"].sum()), refuted=int(changed.sum()),
                   repaired=int((changed & (r["lead"] != truth) & correct).sum()),
                   spoiled=int((changed & (r["lead"] == truth) & ~correct).sum()),
                   located=int(r["located"].sum()), multiple=int((r["located"] & (r["encounters"] > 1)).sum()))
        if twin:
            good = twin[i]["kind"] == twin[i]["truth"]
            out.update(both=int((yes & good).sum()), pairedStrict=int((yes & good & r["strict"]).sum()))
        if "old" in r:
            out.update(kept=int((proven & r["same"]).sum()), keptCorrected=int((proven & r["corrected"]).sum()))
        if i:
            old = group[i-1]["kind"] == truth
            out.update(gained=int((~old & correct).sum()), lost=int((old & ~correct).sum()))
        rows.append(out)
    out = dict(world=world, n=len(kind), rows=rows,
               bySeed=[[(s["kind"][j:j+N]).tolist() for s in group] for j in range(0, len(kind), N)])
    if world == 4:
        out.update(firstDifference=r["diff"].tolist(), rejectsGrid=r["strict"].tolist(),
                   refutedIds=r["refuted"].nonzero()[:, 0].tolist())
    if "old" in r:
        out.update(original=int(r["old"].sum()), same=int(r["same"].sum()), correctedSame=int(r["corrected"].sum()),
                   oldIds=r["old"].nonzero()[:, 0].tolist(), sameIds=r["same"].nonzero()[:, 0].tolist(),
                   correctedIds=r["corrected"].nonzero()[:, 0].tolist())
    return out


@torch.no_grad()
def evaluate():
    batches = [[] for _ in range(6)]
    legacy = []
    with closing(GPU()) as gpu, closing(previous_gpu()) as oldgpu:
        print(gpu.device, flush=True)
        for m, seed, prev in zip(teams(), SEEDS, OLD, strict=True):
            op, wall = exam(N, prev, 4)
            before = check_history(m, op, wall, oldgpu)
            legacy.append(batch(m, op, wall, 4, gpu, before))
            for world in range(6):
                op, wall = exam(N, seed, min(world, 4))
                if world == 5:
                    wall = uniform(wall)
                block = batch(m, op, wall, world, gpu)
                batches[world].append(block)
                print(seed, world, [int((r["kind"] == 4).sum()) for r in block], flush=True)
        groups = [join(b) for b in batches]
        stats = [summary(groups[w], w, groups[5] if w == 4 else None) for w in range(5)]
        past = summary(join(legacy), 4)
        assert (past["original"], past["same"], past["correctedSame"]) == (21, 16, 6)
        return dict(policies=POLICIES, worlds=WORLDS, stats=stats, legacy=past,
                    twin=summary(groups[5], 5), seeds=SEEDS, oldSeeds=OLD, n=N, device=gpu.device)


def publish(data):
    cases = [dict(name="同开场换匀速", seed=41, world=1, goal=[24, 9]),
             dict(name="跨时改判", seed=7, world=4, goal=[7, 9]),
             dict(name="匀速与停顿交锋", seed=14, world=4, goal=[7, 23]),
             dict(name="猜中仍有疑点", seed=8, world=4, goal=[8, 22]),
             dict(name="推翻后也会错", seed=36, world=1, goal=[23, 10]),
             dict(name="重看上课种子 49", seed=49, world=4, goal=[25, 22])]
    demo = run_experiment(41, 4, [24, 9])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
