"""从随机权重训练，定期冻结网络，用一把单独的尺子读出位置。"""

import json
from pathlib import Path
from time import perf_counter

import torch

from model import BallJEPA, DIM, objective
from physics import CONTEXT, FUTURE, SIZE, sample, render, rollout, baseline

RUNS = Path(__file__).resolve().parent / "runs"
STEPS, BATCH, SEED = 2600, 96, 73
TEST_SIZE = 256


def numbers(tensor):
    return tensor.detach().double().numpy().round(7).tolist()


def examples():
    # 教学样例与均值统计分开，参数仅定义观测场景，不参与训练。
    specs = [
        ("右墙反弹", [15, 7], [1.72, 0.94]),
        ("直线运动", [5, 27], [1.15, -1.2]),
        ("先后撞两面墙", [21, 17], [1.3, 1.45]),
        ("观察时撞墙", [26, 23], [1.67, -0.86]),
        ("跨场反弹", [12, 22], [2.84, -1.33]),
        ("连续折返", [6, 6], [2.9, 1.6]),
    ]
    start = torch.tensor([s for _, s, _ in specs], dtype=torch.float32)
    velocity = torch.tensor([v for _, _, v in specs])
    xy = rollout(start, velocity, CONTEXT + FUTURE)
    ref = baseline(xy)
    return xy, [dict(title=name, xy=numbers(xy[i]), rule=numbers(ref[i]), fast=i >= 4)
                for i, (name, _, _) in enumerate(specs)]


def errors(estimate, actual):
    return (estimate - actual).norm(dim=-1)


def make_exam():
    # 三路随机数互不影响。测试集、读出器校准集都不会进优化器。
    check = torch.Generator().manual_seed(202612)
    xy = torch.cat([sample(TEST_SIZE, check, fast) for fast in (False, True)])
    calibration = sample(768, torch.Generator().manual_seed(895))[:, 0]
    cases, scenes = examples()
    stats = []
    for group in xy.split(TEST_SIZE):
        target = group[:, CONTEXT:]
        stats.append(dict(rule=errors(baseline(group), target).mean().item(),
                          still=errors(group[:, CONTEXT - 1:CONTEXT], target).mean().item()))
    return dict(xy=xy, observed=render(xy[:, :CONTEXT]), calibration=calibration,
                images=render(calibration), scenes=scenes, examples=render(cases), stats=stats)


@torch.no_grad()
def evaluate(net, exam, step):
    # 线性探针相当于一把尺子。每次用独立图片和坐标重新刻度，然后冻结。
    # 读出器只用于可视化与评分，不参与 JEPA 梯度计算。
    z = net.encode(exam["images"])
    center = z.mean(0)
    x = z - center
    y = exam["calibration"]
    origin = y.mean(0)
    weights = torch.linalg.solve(x.T @ x + 0.001 * len(x) * torch.eye(DIM), x.T @ (y - origin))

    def decode(latent):
        return (latent - center) @ weights + origin

    prediction = net(exam["observed"])
    position_error = errors(decode(prediction), exam["xy"][:, CONTEXT:])
    normal, fast = position_error.split(TEST_SIZE)
    # 在固定常速考卷上比较隐藏特征，避免监控曲线被每批不同的球速主导。
    target = net.encode(render(exam["xy"][:TEST_SIZE, CONTEXT:]))
    mse = (prediction[:TEST_SIZE] - target).square().mean()
    scene = exam["examples"]
    guessed = net(scene[:, :CONTEXT])
    actual = net.encode(scene[:, CONTEXT:])
    snapshot = dict(step=step, mse=mse.item(), std=z.std(0).mean().item(),
                    normal=normal.mean().item(), fast=fast.mean().item(),
                    horizon=numbers(torch.stack((normal.mean(0), fast.mean(0)))),
                    paths=numbers(decode(guessed)), guess=numbers(guessed), target=numbers(actual))
    return snapshot, dict(center=center, weights=weights, origin=origin)


def train(mode, publish, should_stop, *, filename="latest"):
    if mode not in ("normal", "plain"):
        raise ValueError("未知实验")
    # 此实验规模很小，固定 4 条 CPU 线程，不依赖显卡驱动。
    torch.set_num_threads(4)
    torch.random.default_generator.manual_seed(SEED)
    stream = torch.Generator().manual_seed(312)
    net = BallJEPA()
    exam = make_exam()
    run = dict(mode=mode, steps=STEPS, batch=BATCH, seed=SEED, count=TEST_SIZE,
               device="CPU", size=SIZE, context=CONTEXT, future=FUTURE,
               parameters=sum(p.numel() for p in net.parameters()),
               scenes=exam["scenes"], stats=exam["stats"], history=[])
    start = perf_counter()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00025)
    for step in range(STEPS + 1):
        checkpoint = step in (0, 1, 10, 25, 50) or step % 100 == 0 or step == STEPS
        update = None
        if step:
            # 唯一进入损失函数的训练数据是每次新生成的一批灰度视频。
            frames = render(sample(BATCH, stream))
            loss = objective(net, frames, regularize=mode == "normal")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if checkpoint:
                # 只记录一个连接，方便观察一次梯度更新，不改变训练过程。
                layer = net.predictor[-1]
                update = dict(before=layer.weight[0, 0].item(), gradient=layer.weight.grad[0, 0].item(),
                              lr=opt.param_groups[0]["lr"], loss=loss.item())
            opt.step()
            schedule.step()
            if checkpoint:
                with torch.no_grad():
                    update["after"] = layer.weight[0, 0].item()
                    update["lossAfter"] = objective(net, frames, mode == "normal").item()

        stop = should_stop()
        if checkpoint or stop:
            snapshot, probe = evaluate(net, exam, step)
            snapshot["update"] = update
            run["history"].append(snapshot)
            run["seconds"] = round(perf_counter() - start, 2)
            if stop or step == STEPS:
                RUNS.mkdir(exist_ok=True)
                dest = RUNS / (filename + ".pt")
                tmp = dest.with_suffix(".pt.tmp")
                torch.save(dict(model=net.state_dict(), probe=probe, mode=mode, step=step), tmp)
                tmp.replace(dest)
            publish(run)
            if stop:
                break
    return run


if __name__ == "__main__":
    # 两个内置回放沿用同一套初始权重、训练数据和测验，唯一变量是特征约束。
    for mode, filename in [("normal", "demo"), ("plain", "plain")]:
        def report(run):
            s = run["history"][-1]
            if s["step"] in (0, 50, 100, 200, 400, 800, 1600, STEPS):
                print(mode, s["step"], "常速/高速误差、特征MSE、标准差",
                      *(round(s[k], 6) for k in ("normal", "fast", "mse", "std")), flush=True)

        record = train(mode, report, lambda: False, filename=filename)
        (RUNS / (filename + ".json")).write_text(
            json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8")
        print("运行秒数", record["seconds"], "对照误差", record["stats"], flush=True)
