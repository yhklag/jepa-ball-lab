"""第三课。用被遮挡的过去预测无遮挡的未来特征，独立评估藏球位置和露面时间。"""

import json
from time import perf_counter

import torch

from experiment import RUNS, SEED, TEST_SIZE, errors, numbers
from model import BallJEPA, DIM, objective
from physics import CONTEXT, FUTURE, RADIUS, SIZE, render, rollout

STEPS, BATCH = 2400, 96
T = CONTEXT + FUTURE


def generator(seed):
    return torch.Generator().manual_seed(seed)


def crossings(n, rng, paired=False):
    """第 3 帧球心已越过入侧边缘约 1 像素，第 4 帧整球消失。"""
    u = torch.rand(n, 7, generator=rng)
    widths = 8 + 2 * (u[:, 0] * 3).long()
    signs = torch.where(u[:, 1] < 0.5, -1, 1)
    x = SIZE / 2 + signs * (0.82 + 0.28 * u[:, 2] - widths / 2)
    anchor = torch.stack((x, 5 + 22 * u[:, 3]), 1)
    vy = 1.3 * u[:, 4] - 0.65
    if paired:
        # 两半逐一配对，锚点、竖直速度、挡板都相同，只有水平速度不同。
        speed = torch.cat((0.9 + 0.2 * u[:, 5], 1.64 + 0.24 * u[:, 6]))
        widths, signs, vy = widths.repeat(2), signs.repeat(2), vy.repeat(2)
        anchor = anchor.repeat(2, 1)
    else:
        speed = 0.9 + 0.98 * u[:, 5]
    velocity = torch.stack((signs * speed, vy), 1)
    xy = rollout(anchor - 2 * velocity, velocity, T)
    xy[:, 2] = anchor  # 消除浮点误差，使配对的第 3 帧逐像素相同。
    return xy, widths


def cover(frames, widths):
    """挡板只挡住摄像机。板内列置黑，与背景同色，不改变小球轨迹。"""
    columns = torch.arange(SIZE) + 0.5
    blocked = (columns - SIZE / 2).abs() < widths[:, None] / 2
    return frames.masked_fill(blocked[:, None, None, :], 0)


def training_batch(rng):
    xy, widths = crossings(BATCH, rng)
    frames = render(xy)
    # 前 4 帧来自遮挡视角。目标编码器用模拟器的干净未来帧，不用坐标标签。
    frames[:, :CONTEXT] = cover(frames[:, :CONTEXT], widths)
    return frames


def emergence(path, widths):
    """从 +1 开始找板外首个非黑像素。窗口内始终看不见时记为 0。"""
    visible = cover(render(path), widths).amax((-1, -2)) > 0
    first = visible.long().argmax(1)
    side = (path[torch.arange(len(path)), first, 0] - SIZE / 2).sign()
    seen = visible.any(1)
    return visible, (first + 1) * seen, side * seen


def make_exam():
    # 前一半慢、后一半快。各半最后三条为独立例题。
    exam, board = crossings(TEST_SIZE, generator(31001), paired=True)
    examples, boards = crossings(3, generator(31105), paired=True)
    xy = torch.cat([exam[:TEST_SIZE], examples[:3], exam[TEST_SIZE:], examples[3:]])
    widths = torch.cat([board[:TEST_SIZE], boards[:3], board[TEST_SIZE:], boards[3:]])
    observed = cover(render(xy[:, :CONTEXT]), widths)
    target = xy[:, CONTEXT:]
    visible, times, side = emergence(target, widths)
    calibration = RADIUS + (SIZE - 2 * RADIUS) * torch.rand(768, 2, generator=generator(31002))
    return dict(xy=xy, widths=widths, observed=observed, target=target,
                hidden=~visible, times=times, side=side,
                calibration=calibration, images=render(calibration))


def fit_probe(net, exam):
    z = net.encode(exam["images"])
    center = z.mean(0)
    x = z - center
    y = exam["calibration"]
    origin = y.mean(0)
    weights = torch.linalg.solve(x.T @ x + 0.001 * len(x) * torch.eye(DIM), x.T @ (y - origin))
    return dict(center=center, weights=weights, origin=origin)


def readout(net, frames, probe):
    return (net(frames) - probe["center"]) @ probe["weights"] + probe["origin"]


def split_cases(values):
    slow, fast = values.chunk(2)
    return (torch.cat((slow[:TEST_SIZE], fast[:TEST_SIZE])),
            torch.cat((slow[TEST_SIZE:], fast[TEST_SIZE:])))


def width_ceiling(exam):
    """事后给每种板宽选一个最有利的固定帧数，假设出口侧总猜对。"""
    widths, _ = split_cases(exam["widths"])
    times, _ = split_cases(exam["times"])
    choices = torch.arange(1, FUTURE + 1)
    return sum(int(((times[widths == w, None] - choices).abs() <= 1).sum(0).max())
               for w in widths.unique())


def score(path, exam):
    _, times, side = emergence(path, exam["widths"])
    aligned = side == exam["side"]
    valid, sample_ok = split_cases(aligned)
    predicted, sample_times = split_cases(times)
    actual, _ = split_cases(exam["times"])
    spatial, _ = split_cases(errors(path, exam["target"]))
    hidden, _ = split_cases(exam["hidden"])
    late = (predicted - actual).abs()
    slow, fast = predicted.chunk(2)
    slow_ok, fast_ok = valid.chunk(2)
    _, examples = split_cases(path)
    # 漏报和错边也进入命中率分母。只在正确边出现时计算时间误差。
    return dict(error=spatial[hidden].mean().item(), correct=int(valid.sum()),
                absent=int((predicted == 0).sum()), hits=int((valid & (late <= 1)).sum()),
                exact=int((valid & (late == 0)).sum()),
                timing=late[valid].float().mean().item() if valid.any() else None,
                ordered=int((slow_ok & fast_ok & (fast < slow)).sum()),
                paths=numbers(examples), times=sample_times.tolist(), valid=sample_ok.tolist())


@torch.no_grad()
def evaluate(net, exam):
    probe = fit_probe(net, exam)
    observed = exam["observed"]
    # 同一网络、同一把尺子。对照抹去最早两帧的速度线索。
    full = readout(net, observed, probe)
    repeat = readout(net, observed[:, [2, 2, 2, 3]], probe)
    return dict(full=score(full, exam), repeat=score(repeat, exam)), probe


def train(publish, should_stop, *, seed=SEED, filename="lesson3-latest"):
    torch.set_num_threads(4)
    torch.random.default_generator.manual_seed(seed)
    net = BallJEPA()
    stream = generator(seed + 1300)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00025)
    exam = make_exam()
    _, xy = split_cases(exam["xy"])
    _, widths = split_cases(exam["widths"])
    _, times = split_cases(exam["times"])
    hidden, _ = split_cases(exam["hidden"])
    still, _ = split_cases(errors(exam["xy"][:, 2:3], exam["target"]))
    scenes = [dict(xy=numbers(path), width=int(w), time=int(t))
              for path, w, t in zip(xy, widths, times)]
    run = dict(steps=STEPS, batch=BATCH, seed=seed, count=2 * TEST_SIZE, scenes=scenes,
               still=still[hidden].mean().item(), hidden=int(hidden.sum()), ceiling=width_ceiling(exam),
               history=[], demo=filename == "lesson3")
    start = perf_counter()
    for step in range(STEPS + 1):
        if step:
            frames = training_batch(stream)
            opt.zero_grad(set_to_none=True)
            loss = objective(net, frames, regularize=True)
            loss.backward()
            opt.step()
            schedule.step()
        stop = should_stop()
        if step in (0, 10, 50, STEPS) or step % 100 == 0 or stop:
            metrics, probe = evaluate(net, exam)
            run["history"].append(dict(step=step, **metrics))
            run["seconds"] = round(perf_counter() - start, 2)
            if filename and (stop or step == STEPS):
                RUNS.mkdir(exist_ok=True)
                dest = RUNS / (filename + ".pt")
                tmp = dest.with_suffix(".pt.tmp")
                torch.save(dict(model=net.state_dict(), probe=probe, seed=seed, step=step), tmp)
                tmp.replace(dest)
            publish(run)
            if stop:
                break
    return run


if __name__ == "__main__":
    def report(run):
        snap = run["history"][-1]
        if snap["step"] in (0, 100, 500, 1200, STEPS):
            for key in ("full", "repeat"):
                print(snap["step"], key, {k: v for k, v in snap[key].items() if not isinstance(v, list)})

    result = train(report, lambda: False, filename="lesson3")
    (RUNS / "lesson3.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False),
                                       encoding="utf-8")
    print("秒数", result["seconds"], "隐藏帧数", result["hidden"], "停在原地", result["still"])
