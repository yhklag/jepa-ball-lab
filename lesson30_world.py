"""第三十课出题端。主门保持不动，暗中置换三扇副门，提供带外部位置基准的校准夹具。"""
import torch

from lesson3 import generator
from lesson28_world import RADIUS
from lesson29_world import equipment, offsets, readings

GATES = ("主门", "B", "C", "D")
# 每次只在第 37 帧读一个比特。两个位置分别表示第 35、37 帧的已知球心相对门心的偏移。
CENTER = (0., 0.)
FAR = (6., 0.)
AXES = ((1., 0.), (0., 1.), (-1., 0.), (0., -1.))
FIXTURES = ((CENTER, CENTER), (FAR, FAR), (FAR, CENTER), (CENTER, FAR)) + tuple(
    (past, (d*x, d*y)) for x, y in AXES for d in (1.9, 3.6)
    for past in ((d*x, d*y), FAR if d < RADIUS else CENTER))


def shuffle(n, rng, device):
    sub = torch.rand(n, 3, generator=rng).argsort(1) + 1
    return torch.cat([torch.zeros_like(sub[:, :1]), sub], 1).to(device)


def calibrations(state, shift, rng):
    # 生成共同的潜在结果。与追球测量一样使用径向噪声，误触发和漏检按次抽样。
    positions = shift.new_tensor(FIXTURES)
    point = torch.where((state == 4)[..., None, None], positions[:, 0], positions[:, 1])
    d = (point - shift[..., None, :]).norm(dim=-1)
    result = d + .36 * torch.randn(d.shape, generator=rng).to(d.device) <= RADIUS
    flip = torch.rand(d.shape, generator=rng).to(d.device) < .4
    return (result | (flip & (state == 1)[..., None])) & ~(flip & (state == 2)[..., None])


def hidden(exam, seed):
    original = readings(exam, seed)
    n = len(original["state"])
    device = exam["hit"].device
    rng = generator(30000000 + seed)
    order = shuffle(n, rng, device)
    rows = torch.arange(n, device=device)[:, None]
    state, shift = (original[k][rows, order] for k in ("state", "shift"))
    hit = original["hit"].gather(2, order[:, None, :, None].expand_as(original["hit"]))
    known = calibrations(state, shift, rng)
    return dict(hit=hit, known=known, state=state, shift=shift, partner=(order == 1).long().argmax(1))


def wiring_trials(n, rounds, seed, device, unrelated=False):
    """一台装置的接线跨轮固定。每轮全部重抽故障，无关联对照四门边际分布相同。"""
    rng = generator(30100000 + seed)
    order = shuffle(n, rng, device)
    partner = (order == 1).long().argmax(1)
    state, direction = equipment(n * rounds, rng)
    if unrelated:
        prob = torch.tensor([60., 8., 8., 16., 8.])
        state = torch.multinomial(prob, n * rounds * 4, replacement=True, generator=rng).view(-1, 4)
        direction = torch.randint(4, state.shape, generator=rng)
    index = order.repeat(rounds, 1)
    state = state.to(device).gather(1, index)
    shift = offsets(state, direction.to(device).gather(1, index))
    tape = calibrations(state, shift, rng).view(rounds, n, 4, -1)
    return partner, tape
