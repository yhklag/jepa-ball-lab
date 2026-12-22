"""第三十一课独立接线压力测试。只让推断端看到轮流付费的三个光门比特。"""
import torch

from lesson3 import generator
from lesson28_world import RADIUS
from lesson29_world import OFFSETS
from lesson30_world import FIXTURES

LABELS = ("独立", "B", "C", "D", "BC", "BD", "CD")
METHODS = ("三类静态", "七类静态", "七类修正")
PAIRS = ("BC", "BD", "CD")
BENCHES, ROUNDS, WINDOW = 1024, 144, 48
HAZARD = .01
CONFIDENCE = .90
X = FIXTURES[4][1][0]  # 第 30 课夹具，球心在门心右侧 1.9 像素处。
SHIFT = OFFSETS[0][0]


def links(device):
    # 每轮轮换一对副门。每台只可能有一个含主门的共享组，其余控制器独立。
    return torch.tensor([[[True, a in tag, b in tag] for tag in LABELS]
                         for a, b in PAIRS], device=device)


def trials(seed, device, n=BENCHES):
    """生成换线和不换线的配对读数。change 是从 0 开始的首个新接线轮。"""
    rng = generator(31000000 + seed)
    old = torch.randint(7, (n,), generator=rng).to(device)
    new = (old + torch.randint(1, 7, (n,), generator=rng).to(device)) % 7
    change = torch.randint(WINDOW, ROUNDS - WINDOW + 1, (n,), generator=rng).to(device)
    time = torch.arange(ROUNDS, device=device)[:, None]
    enabled = links(device)
    # 各控制器独立施加左、零、右的压力脉冲，概率为 1/4、1/2、1/4。
    shape = (ROUNDS, n, 3)
    draw = torch.randint(4, shape, generator=rng).to(device)
    offset = ((draw == 3).float() - (draw == 0).float()) * SHIFT
    noise = .36 * torch.randn(shape, generator=rng).to(device)

    def measure(tag):
        shared = enabled[time % 3, tag]
        shift = torch.where(shared, offset[..., :1], offset)
        return (X - shift).abs() + noise <= RADIUS

    return old, new, change, measure(torch.where(time < change, old, new)), measure(old)


def likelihood(device):
    """[副门对，三位读数，接线]。同源门必须先把条件似然相乘，再积分共同偏移。"""
    shared = links(device)[:, None, :, :, None]
    offsets = torch.tensor([-SHIFT, 0., SHIFT], device=device)
    weight = offsets.new_tensor([.25, .50, .25])
    p = torch.special.ndtr((RADIUS - (X - offsets).abs()) / .36)
    pattern = torch.arange(8, device=device)[:, None]
    bits = (pattern & torch.tensor([4, 2, 1], device=device)).bool()
    rate = torch.where(bits[None, :, None, :, None], p, 1-p)
    independent = (rate * weight).sum(-1, keepdim=True)
    joint = torch.where(shared, rate, independent).prod(-2)
    return (joint * weight).sum(-1)


def follow(bits):
    """同一串观测交给三组。修正组每轮保留 99% 旧权重，余下均分至其它六类。"""
    device = bits.device
    rates = likelihood(device).log()
    code = 4 * bits[..., 0].long() + 2 * bits[..., 1] + bits[..., 2]
    logp = rates.new_zeros((bits.size(1), 3, 7))
    logp[:, 0, [0, 4, 5, 6]] = -torch.inf
    history = []
    for t, k in enumerate(code):
        # 对数累积让静态组有机会从极小概率恢复。任何一组都看不到真值和换线时间。
        post = (logp + rates[t % 3, k, None, :]).log_softmax(-1)
        history.append(post.exp())
        p = history[-1][:, 2:]
        prior = (1 - HAZARD) * p + HAZARD * (1 - p) / 6
        logp = torch.cat([post[:, :2], prior.log()], 1)
    return torch.stack(history)


def summarize(seed, device):
    old, new, change, bits, baseline = trials(seed, device)
    # 先完成盲推断，再使用真值打分。配对稳定组沿用相同的起算轮。
    prob, stable = follow(torch.cat([bits, baseline], 1)).chunk(2, dim=1)
    rows = torch.arange(len(old), device=device)
    pre = prob[change - 1, rows]
    window = change + torch.arange(WINDOW, device=device)[:, None]
    eligible = pre.gather(2, old[:, None, None].expand(-1, 3, 1)).squeeze(-1) >= CONFIDENCE
    after = prob[window, rows]
    confirm = after.gather(3, new[None, :, None, None].expand(WINDOW, -1, 3, 1)).squeeze(-1)
    recovered = confirm >= CONFIDENCE
    first = recovered.int().argmax(0) + 1
    success = eligible & recovered.any(0)
    level, guess = stable[window, rows].max(-1)
    false = eligible & ((level >= CONFIDENCE) & (guess != old[:, None])).any(0)

    scores = []
    for i in range(3):
        count = int(eligible[:, i].sum())
        hits = int(success[:, i].sum())
        errors = int(false[:, i].sum())
        delay = first[:, i][success[:, i]]
        scores.append(dict(
            before=float((pre[:, i].argmax(-1) == old).float().mean()),
            end=float((prob[-1, :, i].argmax(-1) == new).float().mean()),
            stable=float((stable[-1, :, i].argmax(-1) == old).float().mean()),
            falseN=count, falseCount=errors, falseRate=errors/count if count else None,
            eligible=count, recovered=hits, rate=hits/count if count else None,
            median=float(delay.float().quantile(.5)) if hits else None, unresolved=count-hits))
    joint = eligible[:, 1:].all(1)
    count = int(joint.sum())
    hits = success[joint].sum(0).tolist()
    common = dict(eligible=count, recovered=hits, rate=[k/count if count else None for k in hits])
    by_type = []
    correct = prob[-1].argmax(-1) == new[:, None]
    for mask in (new == 0, (new >= 1) & (new <= 3), new > 3):
        include = joint & mask
        by_type.append(dict(n=int(mask.sum()), end=correct[mask].float().mean(0).tolist(),
                            eligible=int(include.sum()), recovered=success[include].sum(0).tolist()))

    # 在已计分的装置中挑一台展示，旧三类曾经适用，换线后要放宽假设才有机会答对。
    show = (eligible.all(1) & success[:, 2] & ((new == 0) | (new > 3)) &
            (prob[-1, rows, 2, new] >= CONFIDENCE) & (prob[-1, rows, 1, new] < .5))
    j = int((2 * show + success[:, 2]).argmax())
    demo = dict(old=int(old[j]), new=int(new[j]), change=int(change[j])+1,
                probs=prob[:, j].tolist(), bits=bits[:, j].int().tolist(),
                gates=[PAIRS[t % 3] for t in range(ROUNDS)])
    return dict(n=BENCHES, rounds=ROUNDS, seed=seed, labels=LABELS, methods=METHODS,
                scores=scores, common=common, byType=by_type, demo=demo)
