"""第四课。同样的过去，切换隐藏干预，比较同一预测器知情和未知时的答案。"""

import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS, SEED, TEST_SIZE, errors, numbers
from lesson3 import cover, generator
from model import BallJEPA, DIM
from physics import CONTEXT, FUTURE, RADIUS, render

STEPS, BATCH = 2000, 48
WIDTH = 12
WALL = (17., 16.)
NORMAL = (math.sqrt(3) / 2, -0.5)
KICK_TIME, KICK = 2, -0.95
CUES = ("free", "wall", "kick", "unknown")


def worlds(n, rng):
    """先生成共同历史，再从第 4 帧的同一状态分出三条真实轨迹。单位为像素和帧。"""
    u = torch.rand(n, 4, generator=rng)
    start = torch.stack((11.7 + 0.55 * u[:, 0], 14 + 4 * u[:, 1]), 1)
    v = torch.stack((0.9 + 0.47 * u[:, 2], 0.36 * u[:, 3] - 0.18), 1)
    past = start[:, None] + torch.arange(1 - CONTEXT, 1)[None, :, None] * v[:, None]
    t = torch.arange(1, FUTURE + 1)
    free = start[:, None] + t[None, :, None] * v[:, None]

    # 斜墙切线与水平夹角 60°。以圆周第一次接触为碰撞时刻，允许在两帧之间碰壁。
    # 取样范围保证接触在线段内，且 12 帧内都不会再撞外边界。
    normal = torch.tensor(NORMAL)
    speed = v @ normal
    hit = ((torch.tensor(WALL) - start) @ normal - RADIUS) / speed
    change = -2 * speed[:, None] * normal
    wall = free + (t - hit[:, None]).clamp_min(0)[:, :, None] * change[:, None]
    # 第 +2 帧瞬时向上施加冲量。位置连续，下一帧开始看到速度改变。
    kick = free.clone()
    kick[:, :, 1] += KICK * (t - KICK_TIME).clamp_min(0)
    return past, torch.stack((free, wall, kick), 1), hit


def inputs(past):
    return cover(render(past), torch.full((len(past),), WIDTH))


def frozen_encoder():
    # 仅复用第一课的图像编码和坐标探针，条件预测器从随机权重开始。
    state = torch.load(RUNS / "demo.pt", map_location="cpu", weights_only=True)
    encoder = BallJEPA()
    encoder.load_state_dict(state["model"])
    encoder.eval().requires_grad_(False)
    return encoder, state["probe"]


def predictor():
    return nn.Sequential(nn.Linear(CONTEXT * DIM + len(CUES), 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, FUTURE * DIM))


def predict(net, z):
    # 每段过去只编码一次。四种提示分别表示无干预、固定斜墙、固定冲量、未知。
    h = z.flatten(1)[:, None].expand(-1, len(CUES), -1)
    cue = torch.eye(len(CUES)).expand(len(z), -1, -1)
    return net(torch.cat((h, cue), -1)).reshape(len(z), len(CUES), FUTURE, DIM)


def objective(predicted, target):
    # 未知组的同一个答案必须面对三个等概率未来。两种信息条件的总权重相同。
    informed = F.mse_loss(predicted[:, :3], target)
    blind = F.mse_loss(predicted[:, 3:4].expand_as(target), target)
    return (informed + blind) / 2


def decode(z, probe):
    return (z - probe["center"]) @ probe["weights"] + probe["origin"]


def make_exam():
    past, future, _ = worlds(TEST_SIZE, generator(41001))
    examples, outcomes, moments = worlds(6, generator(41002))
    # 另取 1024 个开场估计每种条件的平均轨迹，检查模型是否只学会按提示背路线。
    _, reference, _ = worlds(1024, generator(41003))
    typical = reference.mean(0)
    scenarios = [dict(past=numbers(x), future=numbers(y), hit=float(h))
                 for x, y, h in zip(examples, outcomes, moments)]
    return dict(images=inputs(torch.cat((past, examples))), future=future, scenes=scenarios,
                typical=errors(typical, future).mean((0, 2)).tolist())


def effects(paths):
    """同一次开场，在第 +12 帧把干预终点减去自由运动终点，保留方向。"""
    return paths[:, 1:, -1] - paths[:, :1, -1]


def score(predictions, future):
    offset = errors(effects(predictions), effects(future))
    position = errors(predictions, future)
    return dict(position=numbers(position.mean((0, 2))), avg=position.mean().item(),
                effect=numbers(offset.mean(0)))


@torch.no_grad()
def evaluate(net, features, probe, exam):
    output = decode(predict(net, features), probe)
    test, demo = output[:TEST_SIZE], output[TEST_SIZE:]
    known = test[:, :3]
    # 未知提示只产生一条轨迹，复制到三种真值下分别评分，不能事后挑最像的一条。
    unknown = test[:, 3:4].expand_as(known)
    return dict(known=score(known, exam["future"]), unknown=score(unknown, exam["future"]),
                paths=numbers(demo))


def train(publish, should_stop, *, seed=SEED, filename="lesson4-latest"):
    torch.set_num_threads(4)
    encoder, probe = frozen_encoder()
    torch.random.default_generator.manual_seed(seed)
    net = predictor()
    rng = generator(seed + 4200)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00025)
    exam = make_exam()
    features = encoder.encode(exam["images"])
    run = dict(seed=seed, steps=STEPS, batch=BATCH, count=TEST_SIZE, scenes=exam["scenes"],
               typical=exam["typical"], cues=CUES, width=WIDTH, kick=KICK, kickTime=KICK_TIME,
               wall=WALL, normal=NORMAL, history=[], demo=filename == "lesson4")
    start = perf_counter()
    for step in range(STEPS + 1):
        if step:
            past, future, _ = worlds(BATCH, rng)
            # 目标分支只在训练时读无遮挡未来图。坐标、碰撞瞬间和未来都不进入预测器。
            history = encoder.encode(inputs(past))
            target = encoder.encode(render(future))
            loss = objective(predict(net, history), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        stop = should_stop()
        if step in (0, 10, 25, 50, STEPS) or step % 100 == 0 or stop:
            snapshot = evaluate(net, features, probe, exam)
            run["history"].append(dict(step=step, **snapshot))
            run["seconds"] = round(perf_counter() - start, 2)
            if filename and (stop or step == STEPS):
                RUNS.mkdir(exist_ok=True)
                dest = RUNS / (filename + ".pt")
                tmp = dest.with_suffix(".pt.tmp")
                torch.save(dict(predictor=net.state_dict(), encoder=encoder.encoder.state_dict(),
                                probe=probe, seed=seed, step=step), tmp)
                tmp.replace(dest)
            publish(run)
            if stop:
                break
    return run


if __name__ == "__main__":
    def report(run):
        snap = run["history"][-1]
        if snap["step"] in (0, 100, 500, 1000, STEPS):
            print(snap["step"], snap["unknown"], snap["known"])

    result = train(report, lambda: False, filename="lesson4")
    (RUNS / "lesson4.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False),
                                       encoding="utf-8")
    print("秒数", result["seconds"], "只按条件猜平均路线", result["typical"])
