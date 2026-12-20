"""第八课。固定五个预测器，分开检查输入陌生度、成员分歧和事后可见的偏移。"""

import json
from functools import lru_cache

import torch

from experiment import RUNS, errors, numbers
from lesson3 import generator
from lesson4 import decode
from lesson5 import history, openings, predict
from lesson6 import step
from lesson7 import models
from physics import FUTURE, render

N = 512
TEST_SEED = 83001
LEVELS = (90, 95, 99)
MODES = [
    ("normal", None, 0., 0),
    ("near", 1.2, 0., 0),
    ("fast", 2.8, 0., 0),
    ("gravity", None, .2, 0),
    ("delayed", None, .2, 4),
    ("late", None, .2, 8),
]


def describe(z):
    """最新一帧描述位置，相邻帧的特征差携带运动信息。"""
    return torch.cat((z[:, -1], z.diff(dim=1).flatten(1)), 1)


@lru_cache(maxsize=1)
@torch.no_grad()
def reference():
    encoder, _, _ = models()
    pos, vel = openings(4096, generator(81001))
    z = describe(encoder.encode(render(history(pos, vel))))
    scale = z.std(0).clamp_min(1e-6)
    return z / scale, scale


def forecast(images):
    """只看开场四张图。统一选择不推，预测全程不改。"""
    encoder, nets, probe = models()
    z = encoder.encode(images)
    bank, scale = reference()
    distance = torch.cdist(describe(z) / scale, bank)
    novelty = distance.kthvalue(5, dim=1).values
    actions = z.new_zeros((len(z), 2))
    guesses = torch.stack([predict(net, z, actions) for net in nets], 1)
    paths = decode(guesses, probe)
    mean = paths.mean(1)
    spread = (paths[:, :, -1] - mean[:, None, -1]).square().sum(-1).mean(1).sqrt()
    return dict(novelty=novelty, spread=spread, mean=mean, paths=paths, latent=guesses.mean(1))


def world(pos, vel, gravity, onset):
    """在第 onset 帧之后，每步先增加向下速度，再移动并处理弹性碰撞。"""
    path = []
    acceleration = vel.new_tensor([0., gravity])
    for t in range(FUTURE):
        if t >= onset:
            vel = vel + acceleration
        pos, vel = step(pos, vel)
        path.append(pos)
    return torch.stack(path, 1)


def monitor(latent, frames):
    """按帧比较特征。到第 t 帧的报警只依赖前 t 帧，批处理与逐帧结果相同。"""
    encoder, _, _ = models()
    return errors(encoder.encode(frames), latent[:, :frames.shape[1]])


@torch.no_grad()
def trial(pos, vel, speed, gravity, onset):
    if speed is not None:
        vel = speed * vel / vel.norm(dim=1, keepdim=True)
    past = history(pos, vel)
    r = forecast(render(past))
    actual = world(pos, vel, gravity, onset)
    residual = monitor(r["latent"], render(actual))
    # 真实球心只在物理执行和最终评分时使用，三个报警信号都不读取它。
    member_err = errors(r["paths"][:, :, -1], actual[:, None, -1])
    return dict(**r, past=past, actual=actual, speed=vel.norm(dim=1), residual=residual,
                error=errors(r["mean"][:, -1], actual[:, -1]), member_err=member_err)


@lru_cache(maxsize=1)
def calibrate():
    # 只使用常规环境，参照库、校准题与测试题各用不同的随机种子。
    r = trial(*openings(1024, generator(82001)), None, 0., 0)
    scores = dict(novelty=r["novelty"], spread=r["spread"], residual=r["residual"].amax(1))
    thresholds = {q: {k: torch.quantile(v, q / 100).item() for k, v in scores.items()}
                  for q in LEVELS}
    return thresholds, torch.quantile(r["spread"], .5).item()


def consensus_miss(r, median):
    """低分歧且五个成员各自的终点误差都超过 3 像素。"""
    return (r["spread"] <= median) & (r["member_err"] > 3).all(1)


def summarize(r):
    thresholds, median = calibrate()
    blind = consensus_miss(r, median)
    by_level = {}
    for q, cuts in thresholds.items():
        unusual = r["novelty"] > cuts["novelty"]
        disagree = r["spread"] > cuts["spread"]
        alarm = r["residual"] > cuts["residual"]
        seen = alarm.any(1)
        before = unusual | disagree
        caught = before | seen
        by_level[q] = dict(novelty=int(unusual.sum()), spread=int(disagree.sum()),
                           before=int(before.sum()), by4=int(alarm[:, :4].any(1).sum()),
                           by8=int(alarm[:, :8].any(1).sum()), residual=int(seen.sum()),
                           any=int(caught.sum()), silent=int((~caught).sum()),
                           blindBefore=int((blind & before).sum()),
                           blindBy8=int((blind & alarm[:, :8].any(1)).sum()),
                           blindCaught=int((blind & caught).sum()))
    return dict(n=len(blind), error=r["error"].mean().item(), wrong=int((r["error"] > 3).sum()),
                blind=int(blind.sum()), levels=by_level)


def sample(scene, speed, gravity, onset):
    pos, vel = openings(N, generator(TEST_SEED))
    i = scene - 1
    r = trial(pos[i:i+1], vel[i:i+1], speed, gravity, onset)
    _, median = calibrate()
    return dict(scene=scene, speed=speed, gravity=gravity, onset=onset,
                startSpeed=r["speed"].item(), past=numbers(r["past"][0]),
                novelty=r["novelty"].item(), spread=r["spread"].item(),
                forecast=numbers(r["mean"][0]), paths=numbers(r["paths"][0]),
                actual=numbers(r["actual"][0]), residual=numbers(r["residual"][0]),
                error=r["error"].item(), memberErrors=numbers(r["member_err"][0]),
                blind=bool(consensus_miss(r, median)[0]))


def run_scene(scene, speed, gravity, onset):
    result = sample(scene, speed, gravity, onset)
    result["normal"] = sample(scene, None, 0., 0)
    return result


def evaluate(seed=TEST_SEED):
    calibrate()
    pos, vel = openings(N, generator(seed))
    return {mode: summarize(trial(pos, vel, speed, gravity, onset))
            for mode, speed, gravity, onset in MODES}


if __name__ == "__main__":
    thresholds, median = calibrate()
    cases = {mode: sample(16, speed, gravity, onset) for mode, speed, gravity, onset in MODES}
    data = dict(cases=cases, exam=evaluate(), thresholds=thresholds, median=median)
    (RUNS / "lesson8.json").write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    for mode, row in data["exam"].items():
        print(mode, row["blind"], row["levels"][95])
