"""第二十二课。在各自独立的开场上拟合编辑器、训练读出器、验证物理后果。"""
import json
import math

import torch
from torch.nn import functional as F

from experiment import RUNS
from lesson3 import generator
from lesson4 import frozen_encoder
from lesson20_train import precise_gpu
from lesson21 import NAMES, WIDTH, blank
from lesson21_world import openings
from lesson22 import (FIELDS, METHODS, REQUESTS, WEIGHTS, bank, conditions, edit, editor,
                      load_grus, predict, reader, replay, request)
from lesson22_world import LABELS, TASKS, physical, timing_controls, trials

EDIT_SEED, PROBE_SEED, TEST_SEED = 4100101, 4200101, 4400101
FIT, READ, TEST = 256, 128, 64
BATCH = 512


def pairs():
    """训练对只改变一个属性。植入从没有这条指令的状态开始。"""
    ids = torch.arange(1, len(LABELS))
    count = (LABELS[1:, None] != LABELS[None, 1:]).sum(-1)
    rows = []
    for field in range(3):
        changed = LABELS[1:, None, field] != LABELS[None, 1:, field]
        src, dst = ((count == 1) & changed).nonzero().T + 1
        rows.append(torch.stack([src, dst, request(field, dst)], 1))
    rows.append(torch.stack([torch.zeros_like(ids), ids, request(4, ids)], 1))
    return rows


def mean_shift(h, rows):
    # 同一请求在所有拟合开场、所有合法原值上的平均改变量。
    src, dst, commands = torch.cat(rows).to(h.device).T
    avg = h.mean(0)
    delta = avg[dst] - avg[src]
    by_request = torch.zeros(len(REQUESTS), WIDTH, device=h.device)
    by_request.index_add_(0, commands, delta)
    return by_request / commands.bincount()[:, None]


def fit_editor(h, guard=None, both=False):
    torch.manual_seed(2201)
    model = editor().to(h.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
    rows = pairs()
    query = REQUESTS.to(h.device)
    rng = generator(2202)
    steps = 3200
    # 各种任务占四分之一，目标只在计算训练损失时使用。
    batches = torch.cat([r[torch.randint(len(r), (steps, BATCH // 4), generator=rng)]
                         for r in rows], 1).to(h.device)
    openings_ix = torch.randint(len(h), (steps, BATCH), generator=rng).to(h.device)
    for t, (idx, batch) in enumerate(zip(openings_ix, batches)):
        src, dst, cmd = batch.T
        pred = edit(model, h[idx, src], query[cmd])
        loss = F.mse_loss(pred, h[idx, dst])
        if guard is not None:
            # 保留项由辅助读出器监督。它与评分探针使用不同开场和初始化。
            # 植入请求三项都指定，没有保留项。双重约束同时监督目标和保留项。
            net, last, helper, labels, protect = guard
            _, updated = net.body(last[idx], pred[None])
            out = helper(updated[0]).split((9, 4, 6), -1)
            losses = torch.stack([F.cross_entropy(scores, y, reduction="none")
                                  for scores, y in zip(out, labels[dst].T)], 1)
            loss = loss + .02 * (losses if both else losses * protect[cmd]).sum(1).mean()
        opt.param_groups[0]["lr"] = .003 * (.55 + .45 * math.cos(math.pi * t / steps))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval().requires_grad_(False), mean_shift(h, rows)


def fit_probe(h, seed=2203):
    torch.manual_seed(seed)
    probe = reader().to(h.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=.004, fused=True)
    labels = LABELS.to(h.device)
    rng = generator(seed + 1)
    ix = torch.randint(len(h), (1800, BATCH), generator=rng).to(h.device)
    ids = torch.randint(1, len(LABELS), ix.shape, generator=rng).to(h.device)
    ids[:, :64] = 0
    for bg, col in zip(ix, ids):
        out = probe(h[bg, col]).split(tuple(k + 1 for k in FIELDS), -1)
        loss = sum(F.cross_entropy(logit, y) for logit, y in zip(out, labels[col].T))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return probe.eval().requires_grad_(False)


def fit_editors(net, base):
    h = bank(net, base)
    plain, means = fit_editor(h)
    helper = fit_probe(read_state(net, base, h), seed=2213)
    protect = torch.stack([part.sum(1) == 0 for part in REQUESTS.split(FIELDS, -1)], 1)
    guard = net, base[:, -1:], helper, LABELS.to(h.device), protect.to(h.device)
    # cuDNN 反传到编辑器输入需要训练模式。单层 GRU 无 dropout，权重始终冻结。
    net.body.train()
    try:
        guarded, _ = fit_editor(h, guard)
        balanced, _ = fit_editor(h, guard, both=True)
    finally:
        net.body.eval()
    return [plain, guarded, balanced], means


def read_state(net, base, h):
    # 每条指令在第 30 帧或更早发出，所有分支共享第 31 帧观察和空动作。
    last = base[:, -1:].repeat_interleave(h.size(1), 0)
    _, state = net.body(last, h.reshape(1, -1, WIDTH))
    return state.view_as(h)


def evaluate(task, reads, paths, target, truth, factual):
    ok = reads == LABELS[target].to(reads.device)
    all_right = ok.all(-1)
    if task == 4:
        hit, keep = all_right, None
    else:
        field = min(task, 2)
        hit = ok[..., field]
        keep = ok[..., [i for i in range(3) if i != field]].all(-1)
    err = (paths - truth).norm(dim=-1)
    diff = (paths - paths[-1]).norm(dim=-1)
    better = err.mean(-1) < err[0].mean(-1)
    # 消去两条轨迹共有的运动，只考察换指令引起的第一步位置变化。
    effect = truth[:, 0] - factual[:, 0]
    aligned = ((paths[:, :, 0] - paths[0, :, 0]) * effect).sum(-1) > 0
    result = []
    for i in range(len(METHODS)):
        safe = None
        if keep is not None and keep[0].any():
            safe = keep[i, keep[0]].float().mean().item()
        result.append(dict(hit=hit[i].float().mean().item(),
                           safe=safe,
                           keep=None if keep is None else keep[i].float().mean().item(),
                           all=all_right[i].float().mean().item(), err=err[i, :, 0].mean().item(),
                           ade=err[i].mean().item(), ref=diff[i, :, 0].mean().item(),
                           ref4=diff[i].mean().item(),
                           win=better[i].float().mean().item(),
                           joint=(all_right[i] & better[i]).float().mean().item(),
                           aligned=aligned[i].float().mean().item()))
    return result


@torch.no_grad()
def exam(net, encoder, probe, models, means, opening, base, pos, timing_only=False):
    device = base.device
    h = bank(net, base)
    scores = []
    for t, (b, src, dst) in enumerate(trials(len(base))):
        if timing_only and t not in (2, 3):
            continue
        bg = b.to(device)
        states = conditions(models, means, h[bg, src], request(t, dst).to(device), h[bg, dst])
        reads, paths = predict(net, encoder, probe, states, base[bg, -1], pos[bg])
        # 所有预测完成后，才让物理世界给出答案。
        answer = physical(opening, b, dst).to(device)
        scores.append(evaluate(t, reads, paths, dst, answer, physical(opening, b, src).to(device)))
    return scores


@torch.no_grad()
def timing_check(net, encoder, probe, models, means, opening, device):
    # 开场只改变发令记录。沿用原编辑器、探针与两道时间题，不再训练。
    result = {}
    for name, control in zip(("instant", "delayed"), timing_controls(opening)):
        base, pos = blank(encoder, control, device)
        result[name] = exam(net, encoder, probe, models, means, control, base, pos, timing_only=True)
    return result


def experiment():
    device = "cuda"
    encoder = frozen_encoder()[0].to(device)
    fit = blank(encoder, openings(FIT, EDIT_SEED), device)[0]
    read = blank(encoder, openings(READ, PROBE_SEED), device)[0]
    opening = openings(TEST, TEST_SEED)
    base, pos = blank(encoder, opening, device)
    groups, saved = [], []
    for net, name in zip(load_grus(device), NAMES):
        models, means = fit_editors(net, fit)
        probe = fit_probe(read_state(net, read, bank(net, read)))
        scores = exam(net, encoder, probe, models, means, opening, base, pos)
        timing = timing_check(net, encoder, probe, models, means, opening, device)
        groups.append(dict(scores=scores, timing=timing))
        saved.append(dict(editors=[model.cpu().state_dict() for model in models],
                          reader=probe.cpu().state_dict(), means=means.cpu()))
        print(name, "三项全对", [[round(row[j]["all"], 4) for row in scores] for j in (2, 3, 4)], flush=True)
    report = dict(models=NAMES, tasks=TASKS, methods=METHODS, groups=groups, n=TEST * 24,
                  fit=FIT, probe=READ, testSeed=TEST_SEED, device=torch.cuda.get_device_name())
    result = replay(2, report, saved)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False)
    torch.save(saved, WEIGHTS)
    (RUNS / "lesson22.json").write_text(text, encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(3)
    with precise_gpu():
        experiment()
