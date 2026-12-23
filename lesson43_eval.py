"""第 43 课。按相同开场配对，分开统计固定几何、连续反例和联合反例三道复核。"""
from contextlib import closing
import json

import torch

from lesson39_eval import teams
from lesson40 import uniform
from lesson40_world import WORLDS, exam
from lesson41_eval import N, join
from lesson42_eval import SEEDS as OLD, record as record42
from lesson42_plan import GPU as OldGPU
from lesson43 import POLICIES, REPORT, answer, play, run_experiment
from lesson43_plan import GPU

SEEDS = (43101, 43102, 43103)


def record(op, wall, r, world):
    # 沿用上一课的推力与时间上限、同动作配对重放和 68 档匀速裁判。
    row = record42(op, wall, r, world)
    row["rejectsGrid"] = row.pop("strict")
    early, end = r["reads"][1:]
    row["exists42"] = end["exists42"]
    row["uncertain"] = end["uncertain"]
    row["early"] = early["located"] & (early["example"][:, 3] != 0)
    return row


def batch(m, op, wall, world, oldgpu, gpu):
    base = play(m, op, wall, 0, oldgpu)
    first = record(op, wall, base, world)
    # 组 1 只改答题，直接复用组 0 的观察，避免重新采样。
    rows = [first, dict(first, kind=answer(base["reads"][-1], 1))]
    active = play(m, op, wall, 2, gpu)
    stop = play(m, op, wall, 3, gpu)
    assert torch.equal(active["path"][:, :48], stop["path"][:, :48])
    for i in (0, 1):
        for key in ("at", "action"):
            assert torch.equal(active["steps"][i][key], stop["steps"][i][key])
    rows.append(record(op, wall, active, world))
    rows.append(record(op, wall, stop, world))
    for key in ("evidence", "cost", "value"):
        rows[-1][key] = stop["steps"][-1][key]
    return rows


def summary(group, world, twin=None):
    rows, audit = [], []
    for i, r in enumerate(group):
        kind, hit = r["kind"], r["hit"]
        yes = kind == 4
        grid = yes & r["rejectsGrid"]
        clean = r["located"] & ~r["exists"]
        prior = grid & r["located"] & ~r["exists42"]
        joint = prior & ~r["exists"]
        # 基线保留原报告分母与裁判。另对全部组统一算两种口径，配对得失统一用联合口径。
        passed = prior if i == 0 else joint
        out = dict(hits=int(hit.sum()), pushes=int(r["used"].sum()),
                   correct=int((kind == r["truth"]).sum()), paused=int(yes.sum()),
                   wrong=int(((kind >= 0) & (kind != r["truth"])).sum()),
                   defer=int((kind < 0).sum()), supported=int((yes & (r["diff"] > 0)).sum()),
                   grid=int(grid.sum()), strict42=int(prior.sum()), strictJoint=int(joint.sum()),
                   strict=int(passed.sum()), strictHit=int((passed & hit).sum()),
                   excluded=int((yes & (r["truth"] == 4) & clean).sum()),
                   possibleStrict=int((r["rejectsGrid"] & clean & ~r["exists42"]).sum()),
                   open48=int(r["early"].sum()), closed80=int((r["early"] & clean).sum()),
                   stopped=int(r["stop"].sum()))
        if twin is not None:
            good = twin[i]["kind"] == twin[i]["truth"]
            # 容差内仍然存疑而没有具体反例的局不进入反例回放统计。
            witness = grid & r["located"] & r["exists"] & ~r["uncertain"]
            out.update(both=int((yes & good).sum()), falsePause=int((twin[i]["kind"] == 4).sum()),
                       gridOpen=int(witness.sum()), gridUncertain=int((grid & r["uncertain"]).sum()),
                       replayed=int((witness & (r["error"] <= 1e-5)).sum()),
                       replayedAligned=int((witness & r["fixed"]).sum()))
        if i:
            gained, lost = joint & ~old, old & ~joint
            won, missed = hit & ~prev, prev & ~hit
            out.update(gained=int(gained.sum()), lost=int(lost.sum()),
                       gainedHits=int(won.sum()), lostHits=int(missed.sum()),
                       gainedHitsLostStrict=int((won & lost).sum()), lostHitsGainedStrict=int((missed & gained).sum()),
                       gainedBoth=int((won & gained).sum()), lostBoth=int((missed & lost).sum()))
        old, prev = joint, hit
        rows.append(out)
        if world in (4, 5):
            raw = {k: r[k].tolist() for k in ("hit", "diff", "rejectsGrid", "located", "exists42",
                                             "exists", "uncertain", "stop", "early", "evidence", "cost", "value") if k in r}
            audit.append(dict(raw, strict=passed.tolist(), strict42=prior.tolist(), strictJoint=joint.tolist()))
    result = dict(world=world, n=len(kind), rows=rows,
                  bySeed=[[r["kind"][j:j+N].tolist() for r in group] for j in range(0, len(kind), N)])
    if audit:
        result["audit"] = audit
    return result


@torch.no_grad()
def evaluate():
    batches, old = [[] for _ in range(6)], [[], []]
    original_aim = [[], []]
    earlier = json.loads(REPORT.with_name("lesson42.json").read_text("utf8"))
    with closing(OldGPU()) as oldgpu, closing(GPU()) as gpu:
        print(gpu.device, flush=True)
        for i, (m, seed, prev) in enumerate(zip(teams(), SEEDS, OLD, strict=True)):
            for case, results, worlds in ((prev, old, (4, 5)), (seed, batches, range(6))):
                for world in worlds:
                    op, wall = exam(N, case, min(world, 4))
                    if world == 5:
                        wall = uniform(wall)
                    block = batch(m, op, wall, world, oldgpu, gpu)
                    if case == prev:
                        archive = earlier["twin"] if world == 5 else earlier["stats"][4]
                        assert block[0]["kind"].tolist() == archive["bySeed"][i][3]
                        for key, orig in (("hit", "hit"), ("rejectsGrid", "strict"), ("located", "located"),
                                          ("exists42", "exists"), ("diff", "diff")):
                            assert block[0][key].tolist() == archive["audit"][3][orig][i*N:(i+1)*N]
                    if case == seed and world >= 4:
                        # 只换后两推。单独检查首推向内平移 0.25 格的贡献。
                        check = play(m, op, wall, 4, gpu)
                        original_aim[world-4].append([record(op, wall, check, world)])
                    results[world if case == seed else world-4].append(block)
                    print(case, world, [int((r["kind"] == 4).sum()) for r in block], flush=True)
        groups = [join(parts) for parts in batches]
        past = summary(join(old[0]), 4, join(old[1]))
        base = past["rows"][0]
        assert (base["grid"], base["strict"], base["hits"], base["falsePause"]) == (209, 101, 205, 18)
        stats = [summary(groups[w], w, groups[5] if w == 4 else None) for w in range(5)]
        control = summary(join(original_aim[0]), 4, join(original_aim[1]))["rows"][0]
        return dict(policies=POLICIES, worlds=WORLDS, stats=stats, legacy=past, oldFirst=control,
                    twin=summary(groups[5], 5), seeds=SEEDS, oldSeeds=OLD, n=N, device=gpu.device)


CHECK = (43201, 43202, 43203)


@torch.no_grad()
def confirm():
    """仅复核锁定的末组，结果与主实验分开。"""
    pairs = [[], []]
    with closing(GPU()) as gpu:
        for m, seed in zip(teams(), CHECK, strict=True):
            op, wall = exam(N, seed, 4)
            for i, scene in enumerate((wall, uniform(wall))):
                r = play(m, op, scene, 3, gpu)
                pairs[i].append([record(op, scene, r, 4+i)])
    a, b = (join(parts) for parts in pairs)
    pause = summary(a, 4, b)
    row = pause["rows"][0]
    return dict(seeds=CHECK, n=pause["n"], strict=row["strictJoint"], hits=row["hits"],
                strictHit=row["strictHit"], falsePause=row["falsePause"], defer=row["defer"],
                twinDefer=summary(b, 5)["rows"][0]["defer"],
                bySeed=[dict(strict=sum(pause["audit"][0]["strictJoint"][i:i+N]),
                             hits=int(a[0]["hit"][i:i+N].sum()),
                             falsePause=int((b[0]["kind"][i:i+N] == 4).sum()))
                        for i in range(0, pause["n"], N)])


def publish(data):
    cases = [dict(name="停手也拿到证据", seed=48, world=4, goal=[24, 18]),
             dict(name="进球却没查清", seed=46, world=4, goal=[24, 13]),
             dict(name="仍有匀速反例", seed=29, world=4, goal=[22, 19]),
             dict(name="上课自信误判", seed=89, world=1, goal=[23, 20]),
             dict(name="进球后再取证", seed=15, world=4, goal=[7, 18])]
    demo = run_experiment(3, 4, [7, 23])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    result = evaluate()
    result["confirm"] = confirm()
    publish(result)
