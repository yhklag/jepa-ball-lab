"""第二十五课。训练共享动力学，在配对未知序列上先预测后打分。"""
import json
import math

import torch

from lesson3 import generator
from lesson20_train import precise_gpu
from lesson21_world import LEVELS, pushes
from lesson23_world import ACTIONS, openings
from lesson24_world import LAGS
from lesson25 import (METHODS, RUNS, WEIGHTS, frozen_encoder, frozen_gru, inputs,
                      predictor, replay, stream)
from lesson25_world import ROUNDS, SCENARIOS, STEPS, simulate

FIT, TEST = 1536, 256
FIT_SEED, TEST_SEED = 251001, 254001
SEEDS = (2501, 2511, 2521)


@torch.no_grad()
def training_set(enc, net, device):
    film, speed, _, _ = openings(FIT, FIT_SEED)
    film, speed = film.to(device), speed.to(device)
    features, start = inputs(enc, net, film)
    force = pushes(*ACTIONS.T).to(device)
    delays = torch.zeros(FIT, dtype=torch.long, device=device)
    free = simulate(film[:, -1], speed, torch.zeros_like(speed), delays)
    x0 = features[:, :1].expand(-1, 12, -1).clone()
    x0[..., -2:] = 0
    xs, ys, masks = [x0], [(free - start[:, None])[:, None].expand(-1, 12, -1, -1)], [STEPS] * 12
    for d in LAGS:
        x = features.clone()
        anchor = start
        if d:
            anchor = free[:, d - 1]
            x[..., -6:-4] = anchor[:, None] / 8 - 2
            x[..., -4:-2] = (anchor - free[:, d - 2])[:, None]
        target = simulate(film[:, -1, None], speed[:, None], force[None], delays[:, None] + d)
        y = torch.zeros_like(target)
        y[:, :, :STEPS - d] = target[:, :, d:] - anchor[:, None, None]
        xs.append(x)
        ys.append(y)
        masks.extend([STEPS - d] * len(ACTIONS))
    lengths = torch.tensor(masks, device=device)
    valid = torch.arange(STEPS, device=device) < lengths[:, None]
    return (torch.cat(xs, 1).flatten(0, 1), torch.cat(ys, 1).flatten(0, 1),
            valid.repeat(FIT, 1).unsqueeze(-1))


def fit(data, seed):
    x, y, valid = data
    torch.manual_seed(seed)
    model = predictor().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
    batches = torch.randint(len(x), (3800, 512), generator=generator(seed + 1)).to(x.device)
    for t, idx in enumerate(batches):
        loss = ((model(x[idx]) - y[idx]).square() * valid[idx]).mean()
        opt.param_groups[0]["lr"] = .003 * (.52 + .48 * math.cos(math.pi * t / len(batches)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("轨迹训练出现非有限值")
    return model.eval().requires_grad_(False)


def scores(data, first, second):
    t = torch.arange(1, ROUNDS + 1)
    rows = []
    for s in range(len(SCENARIOS)):
        after = (t >= first[:, None]) if s else torch.ones(len(first), ROUNDS, dtype=torch.bool)
        group = []
        for m in range(len(METHODS)):
            alarm, active, confirm, loss, trajectory = (
                data[k][s, m] for k in ("alarm", "active", "confirm", "loss", "trajectory"))
            seven = (s == 3) & (confirm == 7) & after
            nine = (s == 3) & (confirm == 9) & (t >= second[:, None])
            false = (confirm >= 0) & ~seven & ~nine
            force = torch.tensor(LEVELS)[data["action"][s, m] % len(LEVELS)]
            both = seven.any(1) & nine.any(1)

            def delay(event, onset):
                # 从环境开始改变到首次命中，含变点这一推。未命中的局另报比例。
                ok = event.any(1)
                if not ok.any():
                    return None
                return round(float((event[ok].long().argmax(1) + 2 - onset[ok]).float().mean()), 5)

            def avg(x):
                return round(float(x.float().mean()), 7)

            group.append(dict(loss=avg(loss[after]), tail=avg(loss[:, -20:]),
                              trajectory=avg(trajectory[after]), alarm=avg((alarm & after).any(1)),
                              preAlarm=avg((alarm & ~after).any(1)),
                              delay=delay(alarm & after, first) if s else None,
                              active=avg(active.sum(1)), seven=avg(seven.any(1)), nine=avg(nine.any(1)),
                              both=avg(both), falseNew=avg(false.any(1)), meanForce=avg(force),
                              lag7Delay=delay(seven, first), lag9Delay=delay(nine, second),
                              curve=[round(v, 7) for v in loss.mean(0).tolist()]))
            if s == 3:
                proposal = data["proposal"][s, m]
                proposed = ((proposal == 7) & after).any(1) & (
                    (proposal == 9) & (t >= second[:, None])).any(1)
                group[-1].update(cleanBoth=avg(both & ~false.any(1)),
                                 missedProposal=avg(~both & ~proposed),
                                 missedRepeat=avg(~both & proposed))
        rows.append(group)
    return rows


def train():
    enc, net = frozen_encoder()[0].cuda(), frozen_gru().cuda()
    data = training_set(enc, net, "cuda")
    batches, runs = [], []
    for seed in SEEDS:
        model = fit(data, seed)
        result, tape, _ = stream(enc, net, model, TEST, TEST_SEED, "cuda")
        first, second = tape[-2].cpu(), tape[-1].cpu()
        batch = {k: v.cpu() for k, v in result.items() if k != "prior"}
        runs.append(scores(batch, first, second))
        batches.append(batch)
        if seed == SEEDS[0]:
            weights = model.cpu().state_dict()
        print(seed, [g[-1]["loss"] for g in runs[-1]], runs[-1][-1][-1]["both"], flush=True)
    pooled = {k: torch.cat([b[k] for b in batches], 2) for k in batches[0]}
    report = dict(n=TEST, fit=FIT, seeds=SEEDS, testSeed=TEST_SEED, rounds=ROUNDS,
                  device=torch.cuda.get_device_name(), scenarios=SCENARIOS, methods=METHODS,
                  runs=runs, scores=scores(pooled, first.repeat(len(SEEDS)), second.repeat(len(SEEDS))))
    demo = replay(7, report, weights)
    blob = json.dumps(demo, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    RUNS.mkdir(exist_ok=True)
    torch.save(weights, WEIGHTS)
    (RUNS / "lesson25.json").write_text(blob, encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        train()
