"""第 41 课。所有策略共享第 0 帧首推，连续观察 80 帧，进球时刻单独记录。"""
import torch

from experiment import RUNS
from lesson5 import history
from lesson36 import decide
from lesson36_world import judge
from lesson37 import interactive
from lesson40 import counterfactual, frozen, uniform
from lesson40_world import WORLDS, curves, exam, move
from lesson41_plan import POLICIES, plan
from lesson41_sense import infer, library, locate, measure
from physics import CONTEXT, render

REPORT = RUNS / "lesson41.json"


THRESHOLD = .55


def verdict(prob):
    confidence, kind = prob.max(1)
    return torch.where(confidence >= THRESHOLD, kind, -1)


def refuted(r):
    """行动前锁定首选与对手，行动后首选让位且相对赔率至少下降十倍。"""
    s = r["steps"][-1]
    def odds(read):
        prob = read["prob"]
        idx = torch.arange(len(prob))
        return prob[idx, s["target"]]/prob[idx, s["rival"]].clamp_min(1e-12)
    a, b = (odds(read) for read in r["reads"][-2:])
    return s["challenge"] & (b < 1) & (10*b <= a)


@torch.no_grad()
def play(models, op, wall, policy, gpu=None):
    p, v, goal = op
    target = render(goal)
    images = render(history(p, v))
    xy = locate(images)
    pos, vel = xy[:, -1], (xy[:, -1]-xy[:, 0])/(CONTEXT-1)
    steps, reads, traces, paths = [], [], [], []
    for start, count in ((0, 16), (16, 32), (48, 32)):
        if start == 0:
            zero = torch.zeros(len(p), dtype=torch.long)
            s = dict(action=decide(models[0], models[2], images, target), at=zero, decided=0,
                     gain=zero.float(), challenge=zero.bool(), target=zero-1, rival=zero-1)
        else:
            s = plan(models, images, target, pos, vel, state, policy, start, gpu)
        act, delay = s["action"], s["at"]-start
        steps.append(s)
        path, v, _ = move(p, v, wall, start, count, act, delay)
        p = path[:, -1]
        paths.append(path)
        camera = render(path)
        pos, vel, trace = measure(pos, vel, camera, act, delay)
        traces.append(trace)
        state = infer(torch.cat(traces, 1), policy >= 2)
        reads.append(state)
        images = camera[:, -CONTEXT:]
    track = torch.cat(paths, 1)
    hit, reached = judge(track, goal)
    return dict(steps=steps, reads=reads, path=track, kind=verdict(state["prob"]), hit=hit,
                hitAt=hit.long()*reached, frames=torch.full_like(reached, 80))


def describe(r, op, alt):
    reads = [dict(at=0, kind=-1, prob=[], curves=[], located=False, encounters=0,
                  detail="冻结的视觉策略看开场四帧和目标图，先给出共同首推。")]
    steps = []
    base = library()
    for at, s, evidence in zip((16, 48, 80), r["steps"], r["reads"], strict=True):
        action = s["action"][0]
        steps.append(dict(decided=s["decided"], at=int(s["at"][0]), action=action.tolist(),
                          executed=bool(action.norm() > 1e-6), gain=float(s["gain"][0]),
                          challenge=bool(s["challenge"][0]), target=int(s["target"][0]), rival=int(s["rival"][0])))
        prob = evidence["prob"][0]
        guesses = []
        for k in prob.argsort(descending=True).tolist():
            if prob[k] < .001:
                continue
            i = int(evidence["weights"][0, :, k].argmax())
            guess = base[k, i % base.size(1)].clone()
            guess[0] = evidence["x"][0, i//base.size(1)]
            guesses.append(dict(kind=k, wall=curves(guess).tolist()))
        kind = int(verdict(prob[None])[0])
        detail = "没有一类达到 55%，暂缓判断。" if kind < 0 else f"暂选{WORLDS[kind]}。"
        if at == 80 and steps[-1]["challenge"]:
            detail += "原首选相对对手的赔率至少降了十倍且已落后。" if refuted(r)[0] else "未达到推翻原首选的标准。"
        reads.append(dict(at=at, kind=kind, prob=prob.tolist(), curves=guesses, detail=detail,
                          located=bool(evidence["located"][0]), encounters=int(evidence["encounters"][0])))
    entry = dict(steps=steps, reads=reads, kind=int(r["kind"][0]), hit=bool(r["hit"][0]), frames=80,
                 path=r["path"][0].tolist(), hitAt=int(r["hitAt"][0]))
    if alt is not None:
        route, first = counterfactual(op, alt, r)
        entry.update(alternate=route[0].tolist(), difference=int(first[0]))
    return entry


def run_experiment(seed, world, goal):
    models = interactive()
    (p, v, _), wall = exam(1, seed, world)
    op = p, v, p.new_tensor([goal])
    alt = uniform(wall) if world == 4 else frozen(wall) if world else None
    plays = [describe(play(models, op, wall, i), op, alt) for i in range(len(POLICIES))]
    return dict(seed=seed, world=world, goal=goal, past=history(p, v)[0].tolist(),
                wall=curves(wall[0]).tolist(), otherWall=curves(alt[0]).tolist() if world else [], plays=plays)
