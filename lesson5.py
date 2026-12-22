"""第五课。用学到的动作条件模型试算候选，按目标排序，再执行选中的一次推力。"""

import json
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS, SEED, TEST_SIZE, errors, numbers
from lesson3 import generator
from lesson4 import decode, frozen_encoder
from lesson5_world import ACTIONS, SCENES, TARGET_RADIUS
from model import DIM
from physics import CONTEXT, FUTURE, render, rollout

STEPS, BATCH = 3200, 128


def openings(n, rng):
    u = torch.rand(n, 4, generator=rng)
    position = 10 + 12 * u[:, :2]
    angle = 2 * torch.pi * u[:, 2]
    velocity = (0.35 + 0.65 * u[:, 3:]) * torch.stack((angle.cos(), angle.sin()), 1)
    return position, velocity


def history(position, velocity):
    offsets = torch.arange(1 - CONTEXT, 1, device=position.device)
    return position[:, None] + offsets[None, :, None] * velocity[:, None]


def simulate(position, velocity, action):
    """第 4 帧结束后立刻施加一次冲量，之后自由运动，保留撞墙反弹。"""
    return rollout(position, velocity + action, FUTURE + 1)[:, 1:]


def predictor():
    return nn.Sequential(nn.Linear(CONTEXT * DIM + 2, 192), nn.SiLU(),
                         nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, FUTURE * DIM))


def predict(net, features, action):
    x = torch.cat((features.flatten(1), action), dim=-1)
    return net(x).reshape(-1, FUTURE, DIM)


def imagine(net, features, actions, probe):
    """每段历史的特征不变，依次配上全部候选动作，得到 [开场, 动作, 时间, 坐标]。"""
    z = features.repeat_interleave(len(actions), 0)
    guesses = predict(net, z, actions.repeat(len(features), 1))
    return decode(guesses, probe).reshape(len(features), len(actions), FUTURE, 2)


def choose(paths, goals):
    """只按预测终点到目标中心的距离选动作。完全相同的分数选编号较小者。"""
    return errors(paths[:, :, -1], goals[:, None]).argmin(1)


def make_exam():
    position, velocity = openings(TEST_SIZE, generator(51501))
    goals = 4 + 24 * torch.rand(TEST_SIZE, 2, generator=generator(51502))
    start, speed, targets = [torch.tensor(v) for v in zip(*SCENES)]
    examples = history(start, speed)
    observed = torch.cat((history(position, velocity), examples))
    scenes = [dict(past=numbers(x), goal=numbers(g)) for x, g in zip(examples, targets)]
    return dict(position=position, velocity=velocity, goals=goals, images=render(observed),
                scenes=scenes)


def outcome(path, goals):
    distances = errors(path, goals[:, None])
    final = distances[:, -1]
    hits = final <= TARGET_RADIUS
    passed = (distances[:, :-1] <= TARGET_RADIUS).any(1) & ~hits
    return dict(hits=int(hits.sum()), passed=int(passed.sum()), distance=final.mean().item())


@torch.no_grad()
def evaluate(net, features, actions, probe, exam):
    paths = imagine(net, features, actions, probe)
    goals = exam["goals"]
    predicted, examples = paths[:len(goals)], paths[len(goals):]
    # 到这里为止，不访问真实开场状态和任何未来坐标。先锁定动作，再执行。
    ids = choose(predicted, goals)
    chosen = predicted[torch.arange(len(goals)), ids]
    actual = simulate(exam["position"], exam["velocity"], actions[ids])
    result = outcome(actual, goals)
    result.update(expected=outcome(chosen, goals)["hits"],
                  error=errors(chosen[:, -1], actual[:, -1]).mean().item(),
                  paths=examples.double().numpy().round(5).tolist())
    return result


def audit(exam, actions):
    """事后裁判才允许试完所有真实动作。此表不参与模型训练或选择动作。"""
    position, velocity, goals = exam["position"], exam["velocity"], exam["goals"]
    m = len(actions)
    all_paths = simulate(position.repeat_interleave(m, 0), velocity.repeat_interleave(m, 0),
                         actions.repeat(len(goals), 1)).reshape(len(goals), m, FUTURE, 2)
    final = errors(all_paths[:, :, -1], goals[:, None])
    # 随机推力取 64 种非零动作的等概率期望，消除单次抽签的波动。
    return dict(still=outcome(all_paths[:, 0], goals),
                randomRate=(final[:, 1:] <= TARGET_RADIUS).float().mean().item(),
                randomDistance=final[:, 1:].mean().item(),
                reachable=int((final.amin(1) <= TARGET_RADIUS).sum()),
                closest=final.amin(1).mean().item())


def train(publish, should_stop, *, seed=SEED, filename="lesson5-latest"):
    torch.set_num_threads(4)
    encoder, probe = frozen_encoder()
    torch.random.default_generator.manual_seed(seed)
    net = predictor()
    actions = torch.tensor(ACTIONS)
    rng = generator(52000 + seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00025)
    exam = make_exam()
    features = encoder.encode(exam["images"])
    run = dict(seed=seed, steps=STEPS, batch=BATCH, count=TEST_SIZE, radius=TARGET_RADIUS,
               scenes=exam["scenes"], actions=ACTIONS, history=[], demo=filename == "lesson5")
    start = perf_counter()
    for step in range(STEPS + 1):
        if step:
            # 训练只有随机动作和运动视频。目标圈在规划时才出现。
            position, velocity = openings(BATCH, rng)
            action = actions[torch.randint(len(actions), (BATCH,), generator=rng)]
            past = encoder.encode(render(history(position, velocity)))
            target = encoder.encode(render(simulate(position, velocity, action)))
            loss = F.mse_loss(predict(net, past, action), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        stop = should_stop()
        if step in (0, 10, 50, 100, 200, STEPS) or step % 400 == 0 or stop:
            snapshot = evaluate(net, features, actions, probe, exam)
            run["history"].append(dict(step=step, **snapshot))
            if not step:
                run["audit"] = audit(exam, actions)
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
        row = run["history"][-1]
        print({k: v for k, v in row.items() if k != "paths"})

    result = train(report, lambda: False, filename="lesson5")
    (RUNS / "lesson5.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False),
                                       encoding="utf-8")
    print(result["audit"], "秒数", result["seconds"])
