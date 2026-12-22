"""第十九课。按首见读数反推计时机制，冻结解释后才核对新时序。"""
import copy
import json
import math
from functools import lru_cache

import torch

import lesson17 as old
import lesson19_world as world
from experiment import RUNS, numbers
from lesson3 import generator
from lesson12 import entropy
from lesson13 import state
from lesson16 import codes, coefficients, learned, step
from lesson19_world import LAST, START

LABELS = ["即时响应", "随机锁定", "推力延迟", "周期性外力"]
METHODS = ("blind", "one", "fixed", "random", "active")
CLOCKS = torch.tensor([(0, 0, 0)] + [(k, d, 0) for k in (1, 2) for d in range(1, 7)]
                      + [(3, p, f) for p in range(4, 9) for f in range(p)])
KIND, FRAMES, PHASE = CLOCKS.T
MEMBERS = torch.nn.functional.one_hot(KIND, 4).float()
PRIOR = .25 / torch.where(KIND == 3, 5 * FRAMES, torch.where(KIND == 0, 1, 6))
UNSEEN = (LAST - START + 1) * old.CELLS
FIRST = 3  # 第 4 帧左下推，与第十八课种子 2 一致。
BATCH = 16
TEST_SEED = 3900000


def schedules():
    times = [(4,), (6,), (8,), (10,), (4, 7), (5, 9), (4, 7, 10)]
    plans = [(ts, [d] * len(ts)) for ts in times for d in range(8)]
    # 复验的完整时序从不进入动作候选，既有改变方向的拆推也有单推。
    held = [((5, 8), (7, 0)), ((4, 6, 9), (3, 2, 0)), ((5,), (5,)), ((6, 9), (1, 6))]
    commands = torch.zeros(len(plans) + len(held), LAST + 1, 2)
    for i, (ts, directions) in enumerate(plans + held):
        commands[i, list(ts)] = (2.4 / len(ts)) * old.UNIT[list(directions)]
    return commands, len(plans)


COMMANDS, MENU = schedules()


def effect_times():
    t = torch.arange(LAST + 1)
    due = t + (KIND == 2)[:, None] * FRAMES[:, None]
    return torch.where((KIND == 1)[:, None], due.maximum(START + FRAMES[:, None]), due)


DUE = effect_times()


def candidate_inputs(commands):
    """按假设把每次指令移到生效帧。解锁帧允许多条指令叠加。"""
    u = torch.zeros(len(commands), len(CLOCKS), LAST + 1, 2)
    for t in range(START, LAST + 1):
        arrives = (DUE == t).float()
        u[:, :, t] = torch.einsum("atc,ht->ahc", commands, arrives)
        angle = 2 * math.pi * (t - START + PHASE) / FRAMES.clamp_min(1)
        u[:, :, t, 1] += (KIND == 3) * .45 * angle.cos()
    return u


@lru_cache(maxsize=2)
def predictor(device):
    # 单独复制，避免把其他课共用的冻结模型从 CPU 移走。
    return copy.deepcopy(learned()[0]).to(device)


@torch.no_grad()
def imagine(views, device="cpu"):
    """预测端只接收入幕前图像、试射动作及校准照。候选沿用同一冻结速度网络。"""
    past, actions, panel = views
    net = predictor(device)
    x, v = (s.to(device)[:, None, None] for s in state(past))
    spin, drag = codes(actions, panel).to(device)[:, None, None].unbind(-1)
    kicks = candidate_inputs(COMMANDS).to(device)
    hold = ((KIND == 1) & (torch.arange(LAST + 1)[:, None] >= START)
            & (torch.arange(LAST + 1)[:, None] < START + FRAMES)).to(device)
    start = x.expand(-1, len(COMMANDS), len(CLOCKS), -1)
    path = [start]
    for t in range(1, LAST + 1):
        h = torch.stack((spin, drag.expand_as(spin)), -1)
        c = coefficients(net, h)[..., 0, :]
        pos, speed, hit = step(x, v if t < START else v + kicks[:, :, t], c)
        new_spin = .975 * spin * torch.where(hit.any(-1), -.7, 1.)
        if t < START:
            x, v, spin = pos, speed, new_spin
        else:
            x = torch.where(hold[t, :, None], x, pos)
            v = torch.where(hold[t, :, None], v, speed)
            spin = torch.where(hold[t], spin, new_spin)
        path.append(x.expand_as(start))
    return torch.stack(path, -2)


def likelihood(paths):
    # 只用菜单中的预测选择实验。给每个首见结果留出少量模型误差。
    return .99 * old.branch_likelihood(paths[:, :MENU]) + .01 / (UNSEEN + 1)


def top(weights):
    best = (weights @ MEMBERS).argmax(-1)
    return weights.masked_fill(KIND != best[:, None], -1.).argmax(-1)


def design(p, observe, method="active", rng=None):
    """每轮先选动作，随后只接收这次的相机读数。任何策略都不能查询复验题。"""
    n = len(p)
    i = torch.arange(n)
    weights = PRIOR.expand(n, -1)
    used = torch.zeros(n, MENU, dtype=torch.bool)
    noise = entropy(p)
    rows = []
    for t in range(3):
        gain = entropy((weights[:, None, :, None] * p).sum(2)) - (weights[:, None] * noise).sum(-1)
        if not t:
            chosen = torch.full((n,), FIRST)
        else:
            scores = torch.rand(n, MENU, generator=rng) if method == "random" else gain
            scores = scores.masked_fill(used, -torch.inf)
            if method == "fixed":
                scores[:, 8:] = -torch.inf
            chosen = scores.argmax(-1)
        used[i, chosen] = True
        before = top(weights) if t else torch.zeros(n, dtype=torch.long)
        reading = observe(chosen)
        weights = weights * p[i, chosen, :, reading]
        weights = weights / weights.sum(-1, keepdim=True)
        rows.append(dict(choice=chosen, reading=reading, before=before, after=top(weights),
                         belief=weights @ MEMBERS, bits=gain[i, chosen]))
    return rows


def trial(seed, n, device="cpu", demo=False):
    views, secret = world.scenes(n, seed)
    paths = imagine(views, device)
    p = likelihood(paths).cpu()
    actual, due = world.play(secret, COMMANDS)
    i = torch.arange(n)

    def observe(chosen):
        return old.camera(actual[i, chosen, None])[:, 0]

    rounds = design(p, observe)
    if demo:
        return rounds, paths.cpu(), actual, due, secret
    guesses = dict(blind=torch.zeros(n, dtype=torch.long), one=rounds[0]["after"],
                   fixed=design(p, observe, "fixed")[-1]["after"],
                   random=design(p, observe, "random", generator(seed + 1400000))[-1]["after"],
                   active=rounds[-1]["after"])
    # 所有方法已经封卷，随后才读取四道复验题的答案与隐藏参数。
    answer = old.camera(actual[:, MENU:])
    truth = torch.stack(secret[-3:], 1)
    comparison = {}
    for name, idx in guesses.items():
        forecast = old.camera(paths[i.to(device), MENU:, idx.to(device)].cpu())
        guess = CLOCKS[idx]
        kind = guess[:, 0] == truth[:, 0]
        param = kind & (guess[:, 1] == truth[:, 1])
        exact = param & (guess[:, 2] == truth[:, 2])
        comparison[name] = dict(kind=kind, param=param, exact=exact, hit=forecast == answer)
    chosen = torch.stack([r["choice"] for r in rounds], 1)
    return truth, chosen, answer, comparison


def exam(device="cpu", batches=64):
    runs = [trial(TEST_SEED + i, BATCH, device) for i in range(batches)]
    truth, chosen, answers = [torch.cat(col) for col in zip(*[r[:3] for r in runs])]
    kind = truth[:, 0]
    methods = {}

    def rate(mask):
        return float(mask.float().mean()) if mask.numel() else None

    for method in METHODS:
        scores = {k: torch.cat([r[3][method][k] for r in runs]) for k in ("kind", "param", "exact", "hit")}
        methods[method] = dict(kind=rate(scores["kind"]), exact=rate(scores["exact"]),
                               lock=rate(scores["param"][kind == 1]), delay=rate(scores["param"][kind == 2]),
                               period=rate(scores["param"][kind == 3]), phase=rate(scores["exact"][kind == 3]),
                               verify=rate(scores["hit"]), visible=rate(scores["hit"][answers != UNSEEN]),
                               hits=int(scores["hit"].sum()), correct=int(scores["exact"].sum()))
    planned = COMMANDS[chosen].ne(0).any(-1)
    return dict(n=len(truth), checks=answers.numel(), visibleN=int((answers != UNSEEN).sum()),
                counts=kind.bincount(minlength=4).tolist(), methods=methods,
                multi=rate((planned.sum(-1) > 1).any(-1)), late=rate((~planned[:, :, START]).any(-1)))


def history_pair():
    """独立的同状态对照。仅此处为说明状态不足，展示模拟器里的真实位置与速度。"""
    _, secret = world.scenes(1, 6)
    commands = torch.zeros(2, LAST + 1, 2)
    commands[0, 4, 0] = 2.4
    pair, due = world.play(secret, commands)
    a, b = pair[0]
    gap = float((a[7] - b[7]).norm())
    return {"from": 6, "to": 7, "issued": 4, "delay": int(due[0, 4]) - 4,
            "pos": numbers(a[6]), "velocity": numbers(a[6] - a[5]),
            "a": numbers(a[7]), "b": numbers(b[7]), "gap": gap, "floor": gap / 2}


def explain(spec):
    kind, frames, phase = spec.tolist()
    text = ["即时响应", f"锁定 {frames} 帧", f"推力延迟 {frames} 帧",
            f"周期 {frames} 帧，初相位偏移 {phase} 帧"][kind]
    return dict(kind=kind, frames=frames, phase=phase, text=text)


def reading(code):
    if code == UNSEEN:
        return None, None, None, "截止仍未出现"
    t, cell = divmod(code, old.CELLS)
    side = "左" if cell < old.ROWS else "右"
    band = cell % old.ROWS + 1
    return t + START, side, band, f"第 {t + START} 帧 · {side}侧第 {band} 格"


def replay(seed, report, device="cpu"):
    records, predicted, actual, due, secret = trial(seed, 1, device, demo=True)
    frozen = records[-1]
    rounds = []
    for turn in range(4):
        row = records[turn] if turn < 3 else frozen
        j = int(row["choice"][0]) if turn < 3 else MENU
        before = int(row["before"][0]) if turn < 3 else int(frozen["after"][0])
        after = int(row["after"][0])
        ts = COMMANDS[j].ne(0).any(-1).nonzero().flatten()
        pushes = [dict(t=int(t), x=float(COMMANDS[j, t, 0]), y=float(COMMANDS[j, t, 1])) for t in ts]
        path = predicted[0, j, before]
        guess = int(old.camera(path[None, None])[0, 0])
        code = int(old.camera(actual[:, j:j + 1])[0, 0])
        frame, side, band, _ = reading(code)
        reason = ("复现上一课的左下重推。先用即时响应预测，再比较 43 条候选。" if not turn else
                  "冻结前三轮的判断。换一种没有参与推断的推力安排，只核对预测。" if turn == 3 else
                  "从还没用过的推法里，挑预计最能区分候选时间规律的方案。")
        rounds.append(dict(pushes=pushes, effect=DUE[before, ts].tolist(), actualEffect=due[0, ts].tolist(),
                           predicted=numbers(path), actual=numbers(actual[0, j]), visibleAt=frame, side=side,
                           band=band, prediction=reading(guess)[-1], match=code == guess,
                           prior=explain(CLOCKS[before]), estimate=explain(CLOCKS[after]),
                           belief=numbers(row["belief"][0]), bits=float(row["bits"][0]) if turn < 3 else None,
                           reason=reason))
    return dict(seed=seed, labels=LABELS, size=old.SIZE, radius=old.RADIUS, screen=old.SCREEN,
                last=LAST, decision=old.DECISION, truth=explain(torch.stack(secret[-3:], 1)[0]),
                rounds=rounds, history=history_pair(), exam=report)


def run_experiment(seed):
    torch.set_num_threads(2)
    saved = json.loads((RUNS / "lesson19.json").read_text("utf8"))
    return replay(seed, saved["exam"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="用 CUDA 推演候选并计算首见似然")
    device = "cuda" if parser.parse_args().cuda else "cpu"
    torch.set_num_threads(2)
    result = replay(2, exam(device), device)
    (RUNS / "lesson19.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(result["exam"])
