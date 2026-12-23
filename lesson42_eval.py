"""第四十二课。锁定动作后用上课的配对匀速与 68 档速度裁判复核。"""
import json
from contextlib import closing

import torch

from lesson36_world import LIMIT
from lesson39_eval import teams
from lesson41_eval import N, SEEDS as OLD, grid_check, join
from lesson41_plan import GPU as OldGPU
from lesson42 import (POLICIES, REPORT, WORLDS, answer, counterfactual, exam, play,
                      run_experiment, uniform)
from lesson42_plan import GPU

SEEDS = (42101, 42102, 42103)


def record(op, wall, r, world):
    assert r["path"].size(1) == 80 and (r["frames"] == 80).all()
    used = torch.zeros(len(wall), dtype=torch.long)
    for s, start in zip(r["steps"], (0, 16, 48), strict=True):
        power = s["action"].norm(dim=-1)
        assert power.max() <= LIMIT+1e-5 and s["decided"] == start
        assert ((s["at"] >= start) & (s["at"] <= start+(16 if start else 0))).all()
        used += power > 1e-6
    end = r["reads"][-1]
    truth = torch.where(wall[:, 3] > 0, 2, 1) if world == 5 else torch.full_like(used, world)
    diff, strict = torch.zeros_like(used), torch.zeros_like(used).bool()
    error, fixed = torch.zeros_like(used).float(), torch.zeros_like(used).bool()
    if world == 4:
        diff = counterfactual(op, uniform(wall), r)[1]
        strict = (diff > 0) & grid_check(op, wall, r)
        # 裁判单独复放反例。再仅对齐横坐标，分离视觉定位微差，均不回传策略。
        alt = end["example"].clone()
        error = (counterfactual(op, alt, r)[0]-r["path"]).abs().amax((1, 2))
        alt[:, 0] = wall[:, 0]
        fixed = counterfactual(op, alt, r)[1] == 0
    return dict(kind=r["kind"], truth=truth, hit=r["hit"], used=used, diff=diff, strict=strict,
                located=end["located"], exists=end["exists"], stop=r["steps"][-1]["stop"],
                error=error, fixed=fixed,
                early=r["reads"][1]["exists"], confidence=end["prob"][:, 4])


def batch(m, op, wall, world, oldgpu, gpu, ablate):
    # 组 1 不改选推。对同一条实测轨迹再判一次，保证动作与观察完全相同。
    base = play(m, op, wall, 0, oldgpu)
    first = record(op, wall, base, world)
    rows = [first, dict(first, kind=answer(base["reads"][-1], 1))]
    active = play(m, op, wall, 2, gpu)
    stop = play(m, op, wall, 3, gpu)
    assert torch.equal(active["path"][:, :48], stop["path"][:, :48])
    for r in (active, stop):
        rows.append(record(op, wall, r, world))
    if ablate:
        edge = play(m, op, wall, 4, oldgpu)
        assert torch.equal(active["path"][:, :16], edge["path"][:, :16])
        rows.append(record(op, wall, edge, world))
    return rows


def summary(group, world, twin=None):
    rows = []
    for i, r in enumerate(group):
        kind = r["kind"]
        yes = kind == 4
        clean = r["located"] & ~r["exists"]
        passed = yes & r["strict"]
        out = dict(hits=int(r["hit"].sum()), pushes=int(r["used"].sum()),
                   correct=int((kind == r["truth"]).sum()), paused=int(yes.sum()),
                   defer=int((kind < 0).sum()), supported=int((yes & (r["diff"] > 0)).sum()),
                   strict=int(passed.sum()), possibleStrict=int(r["strict"].sum()),
                   strictHit=int((passed & r["hit"]).sum()), excluded=int((yes & clean).sum()),
                   strictExcluded=int((passed & clean).sum()), strictOpen=int((passed & r["exists"]).sum()),
                   open48=int(r["early"].sum()), closed80=int((r["early"] & clean).sum()),
                   thresholdOnly=int((yes & (r["confidence"] >= .68)).sum()),
                   stopped=int(r["stop"].sum()))
        if twin:
            witness = passed & r["exists"]
            out.update(replayed=int((witness & (r["error"] <= 1e-5)).sum()),
                       replayedAligned=int((witness & r["fixed"]).sum()),
                       maxError=float(r["error"].masked_fill(~witness, 0).max()))
            good = twin[i]["kind"] == twin[i]["truth"]
            out.update(both=int((yes & good).sum()), falsePause=int((twin[i]["kind"] == 4).sum()))
        if i:
            prev = group[i-1 if i < 4 else 1]
            old = (prev["kind"] == 4) & prev["strict"]
            out.update(gained=int((passed & ~old).sum()), lost=int((old & ~passed).sum()),
                       gainedHits=int((r["hit"] & ~prev["hit"]).sum()),
                       lostHits=int((~r["hit"] & prev["hit"]).sum()))
        rows.append(out)
    result = dict(world=world, n=len(kind), rows=rows[:4],
                  bySeed=[[s["kind"][j:j+N].tolist() for s in group[:4]] for j in range(0, len(kind), N)])
    if len(rows) > 4:
        result["edgeOnly"] = rows[4]
    if world in (4, 5):
        result["audit"] = [{key: r[key].tolist() for key in ("hit", "diff", "strict", "located",
                                                            "exists", "stop", "early")} for r in group[:4]]
    return result


@torch.no_grad()
def evaluate():
    batches, old = [[] for _ in range(6)], [[], []]
    earlier = json.loads(REPORT.with_name("lesson41.json").read_text("utf8"))
    with closing(OldGPU()) as oldgpu, closing(GPU()) as gpu:
        print(gpu.device, flush=True)
        for i, (m, seed, prev) in enumerate(zip(teams(), SEEDS, OLD, strict=True)):
            for case, results, worlds in ((prev, old, (4, 5)), (seed, batches, range(6))):
                for world in worlds:
                    op, wall = exam(N, case, min(world, 4))
                    if world == 5:
                        wall = uniform(wall)
                    block = batch(m, op, wall, world, oldgpu, gpu, case == seed and world >= 4)
                    if case == prev:
                        archive = earlier["twin"] if world == 5 else earlier["stats"][4]
                        assert block[0]["kind"].tolist() == archive["bySeed"][i][3]
                    results[world if case == seed else world-4].append(block)
                    print(case, world, [int((r["kind"] == 4).sum()) for r in block], flush=True)
        groups = [join(parts) for parts in batches]
        past = summary(join(old[0]), 4, join(old[1]))
        base = past["rows"][0]
        assert (base["strict"], base["hits"], base["falsePause"]) == (107, 131, 87)
        stats = [summary(groups[w], w, groups[5] if w == 4 else None) for w in range(5)]
        return dict(policies=POLICIES, worlds=WORLDS, stats=stats, legacy=past,
                    twin=summary(groups[5], 5), seeds=SEEDS, oldSeeds=OLD, n=N, device=gpu.device)


def publish(data):
    cases = [dict(name="停手后进球", seed=10, world=4, goal=[6, 18]),
             dict(name="过了复核仍有反例", seed=1, world=4, goal=[6, 7]),
             dict(name="暂缓 · 停顿", seed=36, world=4, goal=[23, 10]),
             dict(name="暂缓 · 匀速", seed=36, world=1, goal=[23, 10]),
             dict(name="自信误判", seed=89, world=1, goal=[23, 20])]
    demo = run_experiment(100, 4, [23, 20])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
