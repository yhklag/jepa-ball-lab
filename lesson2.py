"""第二课。让两组模型看同一批运动，只改变背景在时间上是否固定。"""

import copy
import json
from time import perf_counter

import torch

from experiment import RUNS, SEED, TEST_SIZE, errors, numbers
from model import BallJEPA, DIM, objective
from physics import CONTEXT, FUTURE, render, rollout, sample

STEPS, BATCH = 2000, 64
T = CONTEXT + FUTURE
BG, DIM_BALL = 0.06, 0.25
MODES = ("fixed", "shuffle")


def generator(seed):
    return torch.Generator().manual_seed(seed)


def texture(tiles):
    """4 × 4 的随机灰度块，放大到 32 × 32，不改变小球的物理状态。"""
    return tiles.repeat_interleave(8, -2).repeat_interleave(8, -1)


def distractors(paths):
    return render(paths).amax(dim=0) * DIM_BALL


def training_batch(streams):
    # 两个模型共用同一批目标球、干扰球和首帧背景。
    motion, noise, wallpaper = streams
    balls = torch.maximum(render(sample(BATCH, motion)),
                          distractors(sample(2 * BATCH, noise).reshape(2, BATCH, T, 2)))
    bg = texture(torch.rand(BATCH, T, 4, 4, generator=wallpaper) * BG)
    return torch.maximum(balls, bg[:, :1]), torch.maximum(balls, bg)


def opposite(n, rng):
    """构造两条在观察末帧相遇的轨迹。前后各三步留足边距，避免撞墙。"""
    anchor = 8 + 16 * torch.rand(n, 2, generator=rng)
    angle = torch.rand(n, 1, generator=rng) * (2 * torch.pi)
    v = (0.75 + 1.25 * torch.rand(n, 1, generator=rng)) * torch.cat([angle.cos(), angle.sin()], 1)
    pair = []
    for velocity in (v, -v):
        path = rollout(anchor - (CONTEXT - 1) * velocity, velocity, T)
        path[:, CONTEXT - 1] = anchor  # 消除浮点舍入差异，保证末帧逐像素相等
        pair.append(path)
    return pair


def make_trials(xy, reverse, rng):
    n = len(xy)
    tiles = torch.rand(2, n, 1, 4, 4, generator=rng) * BG
    d = sample(2 * n, rng).reshape(2, n, T, 2)
    bg_a, bg_b = texture(tiles)
    noise = distractors(d[:, :, :CONTEXT])
    ball = render(xy[:, :CONTEXT])
    both = torch.maximum(ball, noise)
    observed = dict(base=torch.maximum(both, bg_a), swap=torch.maximum(both, bg_b),
                    clean=torch.maximum(ball, bg_a))
    if reverse is not None:
        observed["reverse"] = torch.maximum(torch.maximum(render(reverse[:, :CONTEXT]), noise), bg_a)
    return observed, tiles, d


def make_exam():
    # 三份独立资料：读出校准、普通考卷、反向考卷。可视化例题单独生成。
    rng = generator(91120)
    calibration = sample(768, rng)
    images = make_trials(calibration, None, rng)[0]["base"][:, 0]
    test = sample(TEST_SIZE, generator(91121))
    normal = make_trials(test, None, generator(91122))[0]
    forward, reverse = opposite(TEST_SIZE, generator(91123))
    direction = make_trials(forward, reverse, generator(91124))[0]
    inputs = {**normal, "forward": direction["base"], "reverse": direction["reverse"]}
    # 每道例题都可切换三种干预，16 帧真值中只向网络传递前 4 帧。
    paths = opposite(8, generator(91125))
    example, tiles, d = make_trials(*paths, generator(91126))
    scenes = [dict(xy=numbers(paths[0][i]), reverse=numbers(paths[1][i]),
                   a=numbers(tiles[0, i, 0]), b=numbers(tiles[1, i, 0]), noise=numbers(d[:, i]))
              for i in range(len(paths[0]))]
    return dict(images=images, calibration=calibration[:, 0], target=test[:, CONTEXT:],
                still=errors(test[:, CONTEXT - 1:CONTEXT], test[:, CONTEXT:]).mean().item(),
                pair=(forward, reverse), inputs=inputs, example=example, scenes=scenes)


@torch.no_grad()
def evaluate(net, exam):
    # 每个模型在当前检查点只拟合一次探针；所有干预都使用这同一把尺子。
    features = net.encode(exam["images"])
    center = features.mean(0)
    x = features - center
    y = exam["calibration"]
    origin = y.mean(0)
    weights = torch.linalg.solve(x.T @ x + 0.001 * len(x) * torch.eye(DIM), x.T @ (y - origin))

    def predict(frames):
        return (net(frames) - center) @ weights + origin

    p = {name: predict(images) for name, images in exam["inputs"].items()}
    forward, reverse = exam["pair"]
    end = forward[:, CONTEXT - 1]
    t = CONTEXT + 2
    # 两条轨迹的预测在第 +3 帧都要落在正确半边，猜在交界线上算错。
    forward_ok = ((p["forward"][:, 2] - end) * (forward[:, t] - end)).sum(1) > 0
    reverse_ok = ((p["reverse"][:, 2] - end) * (reverse[:, t] - end)).sum(1) > 0
    metrics = dict(
        error=errors(p["base"], exam["target"]).mean().item(),
        swapped=errors(p["swap"], exam["target"]).mean().item(),
        clean=errors(p["clean"], exam["target"]).mean().item(),
        drift=errors(p["base"], p["swap"]).mean().item(),
        distract=errors(p["base"], p["clean"]).mean().item(),
        direction=int((forward_ok & reverse_ok).sum()),
        paths={k: numbers(predict(v)) for k, v in exam["example"].items()},
    )
    return metrics, dict(center=center, weights=weights, origin=origin)


def train(publish, should_stop, *, seed=SEED, filename="lesson2-latest"):
    torch.set_num_threads(4)
    torch.random.default_generator.manual_seed(seed)
    nets = [BallJEPA()]
    nets.append(copy.deepcopy(nets[0]))
    opts = [torch.optim.AdamW(net.parameters(), lr=0.003) for net in nets]
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(o, STEPS, eta_min=0.00025) for o in opts]
    streams = [generator(seed + i) for i in (520, 521, 522)]
    exam = make_exam()
    start = perf_counter()
    run = dict(seed=seed, steps=STEPS, count=TEST_SIZE, batch=BATCH, scenes=exam["scenes"],
               bg=BG, dimBall=DIM_BALL, history=[], demo=filename == "lesson2",
               still=exam["still"])
    for step in range(STEPS + 1):
        if step:
            for net, opt, sched, frames in zip(nets, opts, schedules, training_batch(streams)):
                opt.zero_grad(set_to_none=True)
                loss = objective(net, frames, True)
                loss.backward()
                opt.step()
                sched.step()
        stop = should_stop()
        if step in (0, 10, 50, STEPS) or step % 100 == 0 or stop:
            snapshot = dict(step=step)
            checkpoint = dict(step=step, seed=seed)
            for name, net in zip(MODES, nets):
                snapshot[name], probe = evaluate(net, exam)
                checkpoint[name] = dict(model=net.state_dict(), probe=probe)
            run["history"].append(snapshot)
            run["seconds"] = round(perf_counter() - start, 2)
            if filename and (stop or step == STEPS):
                RUNS.mkdir(exist_ok=True)
                dest = RUNS / (filename + ".pt")
                tmp = dest.with_suffix(".pt.tmp")
                torch.save(checkpoint, tmp)
                tmp.replace(dest)
            publish(run)
            if stop:
                break
    return run


if __name__ == "__main__":
    def report(run):
        s = run["history"][-1]
        if s["step"] in (0, 100, 500, 1000, STEPS):
            for key in MODES:
                print(s["step"], key, {k: round(v, 4) for k, v in s[key].items() if k != "paths"}, flush=True)

    result = train(report, lambda: False, filename="lesson2")
    (RUNS / "lesson2.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False),
                                       encoding="utf-8")
