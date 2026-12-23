"""第 39 课分组考核。配对比较共享首推、场景和截止时间，按实际达标截断。"""
import json
from contextlib import closing
from time import perf_counter

import torch

import lesson39_legacy
from lesson36_world import INTERVAL, LIMIT
from lesson37 import ACTORS, WEIGHTS, load_models
from lesson39 import POLICIES, REPORT, WORLDS, exam, play, run_experiment
from lesson39_plan import GPU, TURNS
from lesson39_world import move

N = 128
SEEDS = [39901, 39902, 39903]
PAIRS = [(3, 2), (3, 1), (4, 3), (4, 0), (4, 1)]


def teams():
    weights = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["weights"]
    actors = torch.load(ACTORS, weights_only=True, map_location="cpu")
    return [load_models(g, t, "cpu") for g, t in zip(weights, actors, strict=True)]


def records(r, budget):
    frame = r["frames"]
    used = torch.zeros_like(frame)
    last = torch.full_like(frame, -1)
    initial = last.clone()
    alarm = used.bool()
    changed = used.bool()
    probes, waits, decisions = [], [], []
    for t, s in enumerate(r["steps"]):
        alive = frame > t*INTERVAL
        force = s["action"].norm(dim=-1)
        assert force.max() <= LIMIT+1e-5
        free = s["left"] > 0
        push = force > 1e-6
        assert not (push & ~free).any()
        used += (alive & push).long()
        probes.append(alive & s["probe"])
        waits.append(alive & free & ~push)
        decisions.append(alive & free)
        if t:
            b = s["belief"]
            alarm |= b["alert"] & alive
            changed |= (b["kind"] != 0) & alive
            last = torch.where(alive, b["kind"], last)
            if t == 1:
                initial = last.clone()
    assert used.max() <= budget and not probes[-1].any()
    return dict(hit=r["hit"], used=used, last=last, initial=initial, alert=alarm, changed=changed,
                probes=torch.stack(probes, 1), waits=torch.stack(waits, 1),
                decisions=torch.stack(decisions, 1))


def contrast(opening, wall, r):
    """仅供裁判事后复核。固定已执行动作，填平缺口或冻结挡板，检查最后判断前有无可见差异。"""
    alternative = wall.clone()
    gap = (wall[:, 0, 0] == wall[:, 1, 0]) & (wall[:, 1, 1] <= wall[:, 1, 2])
    alternative[gap, 0, 2] = wall[gap, 1, 2]
    alternative[gap, 1] = wall.new_tensor([0, 1, 0, 0, 0])
    alternative[:, :, 4] = 0
    p, v, _ = opening
    same = torch.ones(len(p), dtype=torch.bool)
    for turn, info in enumerate(r["steps"][:-1]):
        start = turn*INTERVAL
        path, v, _ = move(p, v+info["action"], alternative, start)
        p = path[:, -1]
        end = start+INTERVAL
        match = (path-r["path"][:, start:end]).abs().amax((1, 2)) <= 1e-5
        same &= (r["frames"] <= end) | match
    return same


def summarize(data, world):
    seen = data["last"] >= 0
    correct = data["last"] == world
    first = data["initial"] == world
    probes, waits = data["probes"], data["waits"]
    check = {}
    if world in (3, 4) and "same" in data:
        same = data["same"] & seen
        check["contrast"] = dict(same=int(same.sum()), wrongSame=int((same & ~correct).sum()),
                                 changed=int((seen & ~same).sum()), correctChanged=int((~same & correct).sum()))
    return dict(hits=int(data["hit"].sum()), rate=float(data["hit"].double().mean()), **check,
                pushes=float(data["used"].double().mean()), probes=int(probes.any(1).sum()),
                waits=int(waits.any(1).sum()), alerts=int(data["alert"].sum()),
                observed=int(seen.sum()), correct=int(correct.sum()),
                first=int(first.sum()), repaired=int((~first & correct).sum()),
                regressed=int((first & ~correct).sum()), wrongWins=int((seen & ~correct & data["hit"]).sum()),
                confirmed=int((correct & data["alert"]).sum()), switched=int(data["changed"].sum()),
                probeTurns=probes.sum(0).tolist(), waitTurns=waits.sum(0).tolist(),
                decisions=data["decisions"].sum(0).tolist(),
                histogram=torch.bincount(data["last"]+1, minlength=6).tolist())


def compare(rows):
    result = []
    for new, old in PAIRS:
        a, b = rows[new]["hit"], rows[old]["hit"]
        result.append(dict(new=new, base=old, saved=int((a & ~b).sum()), lost=int((~a & b).sum())))
    return result


def summary(blocks):
    output = []
    for w in range(len(WORLDS)):
        for budget in range(2, 6):
            rows = []
            for policy in range(len(POLICIES)):
                parts = [blocks[seed, budget, policy] for seed in SEEDS]
                sl = slice(w*N, (w+1)*N)
                rows.append({k: torch.cat([r[k][sl] for r in parts]) for k in parts[0]})
            output.append(dict(world=w, budget=budget, n=len(rows[0]["hit"]),
                               rows=[summarize(r, w) for r in rows], pairs=compare(rows),
                               hitsBySeed=[r["hit"].view(len(SEEDS), N).sum(1).tolist() for r in rows]))
    return output


@torch.no_grad()
def evaluate():
    models = teams()
    legacy = lesson39_legacy.check(models)
    print("legacy", legacy["hits"], flush=True)
    blocks = {}
    with closing(GPU()) as gpu:
        print(gpu.device, flush=True)
        for m, seed in zip(models, SEEDS, strict=True):
            scenes = [exam(N, seed, w) for w in range(len(WORLDS))]
            opening = tuple(torch.cat(col) for col in zip(*(s[0] for s in scenes)))
            wall = torch.cat([s[1] for s in scenes])
            first = None
            for budget in range(2, 6):
                start = perf_counter()
                hits = []
                for policy in range(len(POLICIES)):
                    r = play(m, opening, wall, budget, policy, gpu)
                    if first is None:
                        first = r["path"][:, :INTERVAL].clone()
                    assert torch.equal(r["path"][:, :INTERVAL], first)
                    blocks[seed, budget, policy] = records(r, budget)
                    if policy == 4:
                        blocks[seed, budget, policy]["same"] = contrast(opening, wall, r)
                    hits.append(int(r["hit"].sum()))
                print(seed, budget, hits, round(perf_counter()-start, 2), flush=True)
        return dict(stats=summary(blocks), legacy=legacy, device=gpu.device, worlds=WORLDS,
                    policies=POLICIES, seeds=SEEDS, n=N)


def publish(data):
    cases = [dict(name="分歧没有用", seed=99, world=1, goal=[9, 18], budget=3),
             dict(name="移动板改判双板", seed=116, world=2, goal=[24, 18], budget=3),
             dict(name="留到下一推", seed=15, world=1, goal=[7, 18], budget=2),
             dict(name="没看出缺口", seed=31, world=3, goal=[26, 15], budget=3),
             dict(name="没看出移动", seed=31, world=4, goal=[26, 15], budget=3)]
    demo = run_experiment(3, 2, [7, 23], 3)
    REPORT.write_text(json.dumps(dict(**data, cases=cases, **demo),
                                 ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    publish(evaluate())
