"""第三十三课出题端。两种表内组合和三种表外机制各来两次。隐藏时刻只用于出题和评分。"""
import torch

from lesson3 import generator
from lesson28 import gain, probabilities
from lesson28_world import DESIGNS, RADIUS, SITES, scenes
from lesson29 import model
from lesson31_wiring import LABELS, PAIRS, SHIFT, X
from lesson32_world import FAULTS, membership, proposals

ROUNDS = 200
KINDS = ("表内组合", "反向接线", "连续漂移", "复合故障")


def schedule(n, seed):
    rng = generator(33000000+seed)
    known = torch.rand(n, 21, generator=rng).argsort(1)[:, :2]
    # 用同一套双副门接线分别考漂移和双向翻转，避免靠接线标签区分。
    shared = torch.randint(4, 7, (n, 1), generator=rng)
    setup = torch.cat([known, torch.zeros_like(shared), 3*shared, 3*shared], 1)
    order = torch.rand(n, 2, 5, generator=rng).argsort(2)
    repeat = order[:, 0, -1] == order[:, 1, 0]
    order[repeat, 1] = order[repeat, 1].roll(1, 1)
    # 每两段合计 40，打乱时长，避免固定切换点。
    span = torch.randint(16, 25, (n, 5), generator=rng)
    lengths = torch.cat([span, 40-span], 1)
    lengths = lengths.gather(1, torch.rand(n, 10, generator=rng).argsort(1))
    time = torch.arange(ROUNDS)[:, None].expand(-1, n)
    ends = lengths.cumsum(1)
    segment = (time[..., None] >= ends).sum(-1)
    row = torch.arange(n)
    env = order.flatten(1)[row, segment]
    kind = (env - 1).clamp_min(0)
    duration = lengths[row, segment]
    age = time - ends[row, segment] + duration
    reverse = 1-2*torch.randint(2, (n,), generator=rng)
    drift = SHIFT*reverse*(2*age/(duration-1)-1)
    # 两种间歇翻转强度在同一装置重逢时保持不变。
    fp, fn = .65 + .2*torch.rand(2, n, generator=rng)
    state = setup[row, env]
    return dict(env=env, state=state, kind=kind, age=age, returning=segment >= 5,
                dx=drift, fp=torch.where(kind == 3, fp, .4*(state%3 == 1)),
                fn=torch.where(kind == 3, fn, .4*(state%3 == 2)))


def readings(raw, tape, rng):
    u = torch.rand(raw.shape, generator=rng).to(raw.device)
    return torch.where(raw, u >= tape["fn"][..., None], u < tape["fp"][..., None])


def calibrate(tape, rng):
    env = tape["env"]
    device = env.device
    pair = torch.arange(len(env), device=device)[:, None] % len(PAIRS)
    shared = membership(device)[pair, tape["state"]//3]
    dx = SHIFT*(1-2*torch.randint(2, (*env.shape, 3), generator=rng).to(device).float())
    main = torch.where(tape["kind"] == 2, tape["dx"], dx[..., 0])
    tape["dx"] = main
    dx[..., 0] = main
    dx[..., 1:] = torch.where((tape["kind"] == 1)[..., None], -main[..., None],
                              torch.where(shared, main[..., None], dx[..., 1:]))
    bits = (X-dx).abs() + .36*torch.randn(dx.shape, generator=rng).to(device) <= RADIUS
    bits[..., :1] = readings(bits[..., :1], tape, rng)
    return bits


def probes(visible, cal):
    """仅凭两条候选球路选方向。五组做完全相同的三次追球，谁都不能多看一位。"""
    plan = proposals(visible, cal)
    base = plan["table"]
    measure = gain(base[:, :, :2].mean(2), base.new_full((len(base),), .5))
    pick = measure.argsort(dim=1, descending=True, stable=True)[:, :3]
    design = plan["design"].gather(1, pick)
    old = base.gather(3, pick[:, None, None].expand(-1, 2, 6, -1))
    zero = probabilities(model(cal, base.device), plan["paths"]).gather(
        2, design[:, None].expand(-1, 2, -1))[:, :, None]
    # 新模型可用中点、反相及无信息响应作基函数，不提供真实故障率、漂移量或接线。
    table = torch.cat([old, zero, 1-old[:, :, :2], torch.full_like(zero, .5)], 2)
    return dict(table=table, design=design, paths=plan["paths"])


@torch.no_grad()
def prepare(base, n, seed, device, cal):
    tape = {k: v.to(device) for k, v in schedule(n, seed).items()}
    rng = generator(33100000 + seed)
    bits = calibrate(tape, rng)
    truth = torch.randint(2, (ROUNDS, n), generator=rng).to(device)
    parts, lights = [], []
    for j, start in enumerate(range(0, truth.numel(), 256)):
        m = min(256, truth.numel()-start)
        sl = slice(start, start+m)
        visible, exam = scenes(base, m, seed*1000+j, device)
        c = probes(visible, cal)
        row = torch.arange(m, device=device)[:, None]
        idx = c["design"]
        point = exam["physical"][row, truth.flatten()[sl, None], idx]
        site = torch.tensor(SITES, device=device)[DESIGNS.to(device)[idx, 2]]
        shift = tape["dx"].flatten()[sl]
        offset = torch.stack([shift, torch.zeros_like(shift)], 1)
        distance = (point-site-offset[:, None]).norm(dim=-1)
        lights.append(distance + exam["jitter"][:, 0].gather(1, idx) <= RADIUS)
        parts.append(c)
    data = {k: torch.cat([p[k] for p in parts]).unflatten(0, truth.shape) for k in parts[0]}
    data["bits"] = bits
    data["hit"] = readings(torch.cat(lights).view_as(bits), tape, rng)
    tape["truth"] = truth
    return data, tape


def describe(tape, t, i):
    kind = int(tape["kind"][t, i])
    if kind == 1:
        return "B、C、D 与主门反向联动"
    state = int(tape["state"][t, i])
    wire = LABELS[state//3]
    if kind == 2:
        return f'{wire} 同源 · 连续漂移 {float(tape["dx"][t,i]):+.2f} px'
    if kind == 3:
        return f'{wire} 同源 · 误触发 {float(tape["fp"][t,i]):.1%} · 漏检 {float(tape["fn"][t,i]):.1%}'
    return f"{wire} · {FAULTS[state%3]}"
