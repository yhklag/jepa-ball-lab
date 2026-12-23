"""第 40 课。三批独立开场，按题配对。静止孪生场和反事实只供事后评分。"""
import json
from contextlib import closing

import torch

import lesson39_eval as old
from lesson5 import history
from lesson36_world import LIMIT
from lesson39_sense import read
from lesson40 import (POLICIES, REPORT, WORLDS, bank, counterfactual, curves, exam, frozen,
                      play, run_experiment, uniform)
from lesson40_filter import assess, observe
from lesson40_plan import GPU
from physics import CONTEXT, render

SEEDS = (40101, 40102, 40103)
N = 128


def rescore(op, r, cap, original):
    """同一截止帧。可选原课四个 16 帧片段，或本课三个片段，末段允许截断。"""
    walls, types, logw = bank(True, True)
    logw = logw.expand(len(cap), -1)
    images = render(history(*op[:2]))
    start = 0
    for s, count in zip(r["steps"], (16,)*4 if original else (16, 32, 32)):
        delay = torch.zeros_like(cap) if original else s["at"]-start
        pos, vel = read(images)
        camera = render(r["path"][:, start:start+count])
        logw = observe(logw, walls, pos, vel, s["action"], delay, start, camera, (cap-start).clamp(0, count))
        images = camera[:, -CONTEXT:]
        start += count
    return assess(logw.softmax(1), types, True)[1]


def score(op, wall, r, policy, legacy):
    fired = []
    for s in r["steps"]:
        power = s["action"].norm(dim=-1)
        assert power.max() <= LIMIT+1e-5
        fired.append((power > 1e-6) & (r["frames"] > s["at"]))
    used = torch.stack(fired).sum(0)
    retimed = torch.stack([f & (s["at"] > s["decided"]) for f, s in zip(fired, r["steps"])]).any(0)
    walls, types, _ = bank(policy >= 3, legacy)
    posterior = r["reads"][-1]["weights"].softmax(1)
    _, kind = assess(posterior, types, policy == 4)
    # 48 帧时封存预测，再用裁判的未来 32 帧中心位置评分。判静或暂缓也计入。
    estimate = r["reads"][1]["weights"].softmax(1) @ curves(walls)[:, 48:, 1:].mean(-1)
    truth = curves(wall)[:, 49:, 1:].mean(-1)
    error = (estimate[:, 1:]-truth).abs().mean(1)
    flat = (estimate[:, :1]-truth).abs().mean(1)
    return dict(kind=kind, hit=r["hit"], used=used, retimed=retimed, frames=r["frames"],
                changed=counterfactual(op, frozen(wall), r)[1] > 0, mae=error, flat=flat)


def group(models, op, wall, gpu, legacy=False, reference=None):
    results = []
    for policy in range(len(POLICIES)):
        # 最后一组只改变报答案的门槛，直接复用同一条轨迹。
        if policy != 4:
            r = play(models, op, wall, policy, gpu, legacy)
        if not policy:
            first = r["path"][:, :16]
        assert torch.equal(first, r["path"][:, :16])
        row = score(op, wall, r, policy, legacy)
        if reference is not None:
            assert torch.equal(first, reference["path"][:, :16])
            cap = ((reference["frames"]-1)//16)*16
            if policy == 4:
                row["capped"] = rescore(op, r, torch.minimum(cap, r["frames"]), False)
        elif policy == 4 and not legacy and (wall[:, 6] == 1).all():
            row["linearSame"] = counterfactual(op, uniform(wall), r)[1] == 0
        results.append(row)
    return results


def join(batches):
    return [{key: torch.cat([r[key] for r in rows]) for key in rows[0]}
            for rows in zip(*batches, strict=True)]


def summarize(data, world, twins=None, changed=None):
    rows = []
    for i, r in enumerate(data):
        k = r["kind"]
        ok = (k > 0) if world != 0 else (k == 0)
        hits = int(r["hit"].sum())
        row = dict(hits=hits, hitRate=hits/len(k), moving=int((k > 0).sum()), still=int((k == 0).sum()),
                   defer=int((k < 0).sum()), correct=int(ok.sum()), exact=int((k == world).sum()) if world is not None else None,
                   retimed=int(r["retimed"].sum()), pushes=int(r["used"].sum()), frames=int(r["frames"].sum()),
                   counts=torch.bincount(k+1, minlength=6).tolist(), changed=int(r["changed"].sum()),
                   supported=int((r["changed"] & ok).sum()))
        if twins is not None:
            twin = twins[i]["kind"]
            row.update(twinFalse=int((twin > 0).sum()), twinStill=int((twin == 0).sum()),
                       both=int((ok & (twin == 0)).sum()))
        if changed is not None:
            row.update(rescued=int((changed & ok).sum()))
        rows.append(row)
    # 配对比较，不允许不同策略靠提前结束筛掉不同的难题。
    alive = (data[2]["frames"] > 48) & (data[3]["frames"] > 48)
    for r, row in zip(data[2:], rows[2:]):
        if alive.any():
            row.update(mae=float(r["mae"][alive].mean()), flat=float(r["flat"][alive].mean()))
    pairs = []
    for a, b in zip(data[:-1], data[1:]):
        def wins(x, y):
            return [int((~x & y).sum()), int((x & ~y).sum())]
        ka, kb = a["kind"], b["kind"]
        pairs.append(dict(detected=wins(ka > 0, kb > 0), exact=wins(ka == world, kb == world) if world is not None else None,
                          hits=wins(a["hit"], b["hit"])))
    if world == 4:
        same = data[4]["linearSame"]
        linear = (k == 1) | (k == 2)
        rows[4].update(linearSame=int(same.sum()), correctSame=int(((k == 4) & same).sum()),
                       confusedSame=int((linear & same).sum()),
                       confusedDiff=int((linear & ~same).sum()))
    return dict(world=world, n=len(k), rows=rows, pairs=pairs, alive=int(alive.sum()))


def replay(models, gpu):
    batches, twins, details = [], [], []
    with closing(old.GPU()) as previous:
        for team, seed in zip(models, old.SEEDS, strict=True):
            op, w = old.exam(old.N, seed, 4)
            ref = old.play(team, op, w, 3, 4, previous)
            labels = old.records(ref, 3)["last"]
            changed = ~old.contrast(op, w, ref)
            seen = labels >= 0
            assert not ((labels == 4) & changed).any()
            cap = ((ref["frames"]-1)//16)*16
            again = rescore(op, ref, cap, True)
            wall = torch.cat([w[:, 0, :3], w[:, 0, 4:], w.new_tensor([81, 81, 0]).expand(old.N, -1)], 1)
            actual = group(team, op, wall, gpu, True, ref)
            static = group(team, op, frozen(wall), gpu, True)
            # 更难的静态负例，冻结在半程。起点位置分布也随之改变。
            mid = frozen(wall)
            mid[:, 1:3] += 40*wall[:, 3:4]
            half = play(team, op, mid, 4, gpu, True)
            actual[-1].update(challenge=changed, old=labels, again=again, before=ref["hit"], mid=half["kind"])
            for source, dest in ((actual, batches), (static, twins)):
                dest.append([{k: v[seen] for k, v in row.items()} for row in source])
            details.append(dict(seed=seed, ids=seen.nonzero()[:, 0].tolist(),
                                changed=(seen & changed).nonzero()[:, 0].tolist(),
                                old=labels[seen].tolist(), rescored=again[seen].tolist(),
                                new=actual[-1]["kind"][seen].tolist(), twin=static[-1]["kind"][seen].tolist()))
    motion, still = join(batches), join(twins)
    final = motion[-1]
    changed = final["challenge"]
    report = summarize(motion, None, still, changed)
    # 旧题只对比能否识别移动。上课的输出没有方向标签。
    report.pop("world")
    for row in report["rows"]:
        row.pop("exact")
    for pair in report["pairs"]:
        pair.pop("exact")
    report.update(changed=int(changed.sum()), original=int((final["old"] == 4).sum()),
                  oldHits=int(final["before"].sum()), details=details,
                  midFalse=int((final["mid"] > 0).sum()), midDefer=int((final["mid"] < 0).sum()))
    for name in ("again", "capped"):
        found = final[name] > 0
        report[name] = dict(moving=int(found.sum()), rescued=int((found & changed).sum()))
    assert (report["n"], report["changed"], report["original"]) == (261, 57, 19)
    return report


@torch.no_grad()
def evaluate():
    models = old.teams()
    batches = [[] for _ in WORLDS]
    with closing(GPU()) as gpu:
        print(gpu.device, flush=True)
        legacy = replay(models, gpu)
        print("legacy", [r["correct"] for r in legacy["rows"]], flush=True)
        for team, seed in zip(models, SEEDS, strict=True):
            for world in range(len(WORLDS)):
                op, wall = exam(N, seed, world)
                batches[world].append(group(team, op, wall, gpu))
            print(seed, [int((b[-1][-1]["kind"] > 0).sum()) for b in batches], flush=True)
        groups = [join(batch) for batch in batches]
        stats = [summarize(g, w, groups[0] if w else None) for w, g in enumerate(groups)]
        for s, batch in zip(stats, batches):
            s["bySeed"] = [[r["kind"].tolist() for r in rows] for rows in batch]
        return dict(stats=stats, legacy=legacy, device=gpu.device,
                    worlds=WORLDS, policies=POLICIES, seeds=SEEDS, n=N)


def publish(data):
    cases = [dict(name="等四帧再推", seed=75, world=2, goal=[23, 11]),
             dict(name="停顿误判匀速", seed=1, world=4, goal=[6, 7]),
             dict(name="证据不够", seed=60, world=2, goal=[6, 19]),
             dict(name="静板误报", seed=4, world=0, goal=[9, 22]),
             dict(name="猜对也要复核", seed=49, world=4, goal=[25, 22])]
    demo = run_experiment(11, 3, [8, 7])
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo), ensure_ascii=False,
                                 allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
