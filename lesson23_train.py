"""第二十三课。四组同初始化编辑器，共用一个冻结的原版 GRU。"""
import json
import math

import torch
from torch.nn import functional as F

from lesson3 import generator
from lesson20_train import precise_gpu
from lesson23 import (FIELDS, METHODS, QUERIES, RUNS, WEIGHTS, bank, change, conditions, edit, editor,
                      frozen_encoder, frozen_gru, labels, predict, reader, replay, request, rollout)
from lesson23_world import ACTIONS, PAIRS, STATES, openings, physical, task_name

FIT, READ, TEST = 192, 96, 64
FIT_SEED, READ_SEED, TEST_SEED = 231001, 232001, 234001
BATCH, UPDATES = 256, 2400
SEEDS = (2321, 2331, 2341)


def dataset(net, encoder, n, seed, device):
    opening = openings(n, seed)
    rows, actions = torch.cartesian_prod(torch.arange(n), torch.arange(len(ACTIONS))).T
    h, motion = bank(net, encoder, opening, rows, actions, device)
    return h, motion, labels(actions).to(device), opening, rows, actions


def answers(data):
    h, _, _, opening, rows, actions = data
    return torch.stack([physical(opening, s, rows, actions) for s in range(len(STATES))]).to(h.device)


def attribute_loss(probe, h, target):
    return sum(F.cross_entropy(part, y) for part, y in zip(probe(h).split(FIELDS, -1), target.T))


def fit_reader(data, seed):
    h, _, target = data[:3]
    h, target = h.flatten(0, 1), target.flatten(0, 1)
    torch.manual_seed(seed)
    probe = reader().to(h.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=.004, fused=True)
    indices = torch.randint(len(h), (2000, 512), generator=generator(seed + 1)).to(h.device)
    for idx in indices:
        loss = attribute_loss(probe, h[idx], target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return probe.eval().requires_grad_(False)


def fit_editor(net, encoder, data, helper, truth, mode, seed):
    h, motion, target = data[:3]
    torch.manual_seed(seed)
    model = editor().to(h.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
    rng = generator(seed + 1)
    idx = torch.randint(h.size(1), (UPDATES, BATCH), generator=rng).to(h.device)
    # 仅确定环境组用同样多的样本和更新次数，但看不到随机历史。
    pairs = [(a, b, request(a, b)) for a, b in PAIRS if mode > 1 or max(a, b) < 4]
    which = torch.randint(len(pairs), idx.shape, generator=rng)
    batches = torch.tensor(pairs)[which].to(h.device)
    query = QUERIES.to(h.device)
    for step, (rows, batch) in enumerate(zip(idx, batches)):
        src, dst, cmd = batch.T
        pred = edit(model, h[src, rows], query[cmd])
        loss = F.mse_loss(pred, h[dst, rows])
        if mode >= 3:
            loss = loss + .02 * attribute_loss(helper, pred, target[dst, rows])
        if mode == 4:
            # 监督两个等概率分支。不能根据未来抽签结果给编辑器选答案。
            path = rollout(net, encoder, pred, motion[rows])
            loss = loss + .02 * (path[:, None] - truth[dst, rows]).square().mean()
        opt.param_groups[0]["lr"] = .003 * (.55 + .45 * math.cos(math.pi * step / UPDATES))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("编辑器训练未收敛")
    return model.eval().requires_grad_(False)


def train(net, encoder, data, helper, seed):
    models = []
    truth = answers(data)
    # cuDNN 的 GRU 反传需要训练模式。单层、无 dropout，参数始终冻结。
    net.body.train()
    try:
        for mode in range(1, 5):
            models.append(fit_editor(net, encoder, data, helper, truth, mode, seed))
            print(METHODS[mode], "完成", flush=True)
    finally:
        net.body.eval()
    return models


def evaluate(read, paths, target, truth):
    ok = read == target
    correct = ok.all(-1)
    # 每个物理分支先算距离，再求期望。到平均位置的距离另列，不能挑最近的一支。
    error = (paths[:, :, None] - truth).norm(dim=-1).mean((2, 3))
    mid = (paths - truth.mean(1)).norm(dim=-1).mean(-1)
    win = error < error[0]
    stats = dict(env=ok[..., 0], age=ok[..., 1], push=ok[..., 2:].all(-1), all=correct,
                 ade=error, mid=mid, win=win, joint=correct & win)
    return [dict(zip(stats, row)) for row in torch.stack([s.float().mean(1) for s in stats.values()], 1).tolist()]


def order_check(net, encoder, models, probe, data, truth):
    """固定、已等0 → 随机、已等2。两条路线的每一步都在单次训练任务中出现过。"""
    h, motion, target = data[:3]
    order = []
    for model in models:
        time_first = change(model, change(model, h[1], 1, 2), 2, 5)
        env_first = change(model, change(model, h[1], 1, 4), 4, 5)
        states = torch.stack([h[1], time_first, env_first])
        read, paths = predict(net, encoder, probe, states, motion)
        scores = evaluate(read, paths, target[5], truth[5])
        gap = (paths[1] - paths[2]).norm(dim=-1).mean()
        order.append(dict(timeFirst=scores[1], envFirst=scores[2], gap=gap.item(),
                          both=(read[1:] == target[5]).all(-1).all(0).float().mean().item()))
    return order


@torch.no_grad()
def exam(net, encoder, models, probe):
    data = dataset(net, encoder, TEST, TEST_SEED, "cuda")
    h, motion, target, opening, rows, _ = data
    truth = answers(data)
    scores, ambiguous = [], []
    same = (opening[2][:, 1] == opening[2][:, 2]).all(-1)
    mask = same[rows].to(h.device)
    for src, dst in PAIRS:
        states = conditions(models, h, src, dst)
        read, paths = predict(net, encoder, probe, states, motion)
        row = evaluate(read, paths, target[dst], truth[dst])
        # 固定同一个开场、方向和力度，在六种物理均值轨迹中寻找最接近的一种。
        # 不通过探针读数判断预测行为，也不挑选随机抽签中更有利的一支。
        distance = (paths[:, None] - truth.mean(2)[None]).norm(dim=-1).mean(-1)
        # 即时等0与固定等5都在下一帧起效，物理答案相同，必须允许并列。
        match = (distance[:, dst] == distance.amin(1)).float().mean(-1)
        other = [0, 2, 3] if STATES[src][0] == STATES[dst][0] else [1, 2, 3]
        protected = (read[..., other] == target[dst, :, other]).all(-1)
        safe = protected[:, protected[0]].float().mean(-1)
        for stats, rate, keep in zip(row, match.tolist(), safe.tolist(), strict=True):
            stats.update(match=rate, safe=keep)
        scores.append(row)
        if mask.any() and (src, dst) in ((1, 2), (4, 5)):
            ambiguous.append(evaluate(read[:, mask], paths[:, mask], target[dst, mask], truth[dst, mask]))
    return dict(scores=scores, ambiguous=ambiguous, identical=int(same.sum()),
                order=order_check(net, encoder, models, probe, data, truth))


def experiment():
    encoder, net = frozen_encoder()[0].cuda(), frozen_gru().cuda()
    fit = dataset(net, encoder, FIT, FIT_SEED, "cuda")
    read = dataset(net, encoder, READ, READ_SEED, "cuda")
    helper, probe = fit_reader(fit, 2301), fit_reader(read, 2311)
    models = train(net, encoder, fit, helper, SEEDS[0])
    result = exam(net, encoder, models, probe)
    saved = dict(editors=[m.cpu().state_dict() for m in models], probe=probe.cpu().state_dict())
    result["repeats"] = []
    for seed in SEEDS[1:]:
        models = train(net, encoder, fit, helper, seed)
        result["repeats"].append(exam(net, encoder, models, probe))
    torch.save(saved, WEIGHTS)
    publish(result, saved)


def publish(result, saved):
    report = dict(result, methods=METHODS, tasks=[task_name(a, b) for a, b in PAIRS],
                  n=TEST * len(ACTIONS), fit=FIT, probe=READ, test=TEST,
                  testSeed=TEST_SEED, seeds=SEEDS, device=torch.cuda.get_device_name())
    torch.set_num_threads(2)  # 与本机页面重跑相同。
    demo = replay(2, report, saved)
    (RUNS / "lesson23.json").write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    with precise_gpu():
        experiment()
