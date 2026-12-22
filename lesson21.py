"""第二十一课。冻结 GRU，读出和干预其 100 维隐藏状态，随后仍用原预测头。"""
import json

import torch
from torch import nn

from experiment import RUNS, numbers
from lesson3 import generator
from lesson4 import frozen_encoder
from lesson20 import MemoryNet, WEIGHTS as OLD, camera, tokens
from lesson21_world import DIRECTIONS, LAST, LEVELS, openings, outcome, pushes

CUT = 28
DELAYS = (5, 8, 12)
WIDTH, K, RANDOM_N = 100, 10, 32
NAMES = ["上课原版", "变力度版"]
MODES = ["原始", "擦除方向 10 格", "擦除随机 10 格", "擦除整次推力",
         "移植方向 10 格", "移植随机 10 格", "交换全部 100 格"]
WEIGHTS = RUNS / "lesson21.pt"


def frozen_gru(state=None):
    if state is None:
        state = torch.load(OLD, map_location="cpu", weights_only=True)[2]
    model = MemoryNet(2)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def reader():
    # 8 个方向分数、3 个力度分数、1 个连续的已等待时间。
    return nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 12))


def decode(probe, memory):
    scores = probe(memory)
    return scores[..., :8].argmax(-1), scores[..., 8:11].argmax(-1), 3 + 2 * scores[..., 11]


def blank(encoder, opening, device):
    path, actions, _ = opening
    z, pos = camera(encoder, path.to(device))
    return tokens(z, pos, actions.to(device)), pos[:, -1]


def schedule(base, index):
    """只改发令记录。发给 GRU 的输入仍为第二十课的 14 个数。"""
    background, direction, level, lag = index
    x = base[background.to(base.device)]
    x[torch.arange(len(lag)), LAST - lag, -2:] = pushes(direction, level).to(base.device)
    return x


def masks(top, device):
    order = torch.rand(RANDOM_N, WIDTH, generator=generator(21701)).argsort(1)[:, :K]
    ids = torch.cat([top[:1].cpu(), order])
    return torch.zeros(len(ids), WIDTH, dtype=torch.bool).scatter_(1, ids, True).to(device)


def intervene(h, neutral, partner, mask):
    """三种单独条件及两组局部对照。所有分支都从同一对未编辑的记忆取值。"""
    erase = torch.where(mask[:, None], neutral, h)
    swap = torch.where(mask[:, None], h[partner], h)
    return torch.cat([h[None], erase, neutral[None], swap, h[partner][None]])


def forecast(net, x, position, memories):
    # 干预后不给网络原来的记忆。接着读三条真实记录，再从新状态算预测。
    m, n, _ = memories.shape
    suffix = x[:, CUT + 1:].repeat(m, 1, 1)
    _, hidden = net.body(suffix, memories.reshape(1, m * n, WIDTH).contiguous())
    hidden = hidden.view(m, n, WIDTH)
    pred = position + x[:, -1, -4:-2] + net.head(hidden)[..., -2:]
    return hidden, pred


def case(net, base, center, index, partner, mask):
    if (LAST - index[3] > CUT).any():
        raise ValueError("必须先收到指令，才能交换关于它的记忆。")
    x = schedule(base, index)
    source = net.body(x[:, :CUT + 1])[1][0]
    neutral = net.body(base[:, :CUT + 1])[1][0][index[0].to(base.device)]
    edited = intervene(source, neutral, partner, mask)
    hidden, pred = forecast(net, x, center[index[0].to(base.device)], edited)
    return edited, hidden, pred


def demo(encoder, net, probe, top, seed):
    opening = openings(1, seed)
    base, pos = blank(encoder, opening, "cpu")
    mask = masks(top, "cpu")
    keep = [0, 1, 2, RANDOM_N + 2, RANDOM_N + 3, RANDOM_N + 4, -1]
    examples = []
    for lag in DELAYS:
        direction = seed % 4
        ix = torch.tensor([[0, 0], [direction, direction + 4], [2, 2], [lag, lag]])
        edited, hidden, pred = case(net, base, pos, ix, torch.tensor([1, 0]), mask)
        d, s, a = decode(probe, hidden)
        states = []
        for j in keep:
            reads = [[DIRECTIONS[d[j, i]], LEVELS[s[j, i]], round(a[j, i].item(), 3)] for i in range(2)]
            states.append(dict(pred=numbers(pred[j]), decoded=reads, memory=numbers(edited[j])))
        paths = torch.cat([opening[0].expand(2, -1, -1), outcome(opening, ix)[:, None]], 1)
        examples.append(dict(delay=lag, issued=LAST - lag, paths=numbers(paths),
                             pushes=numbers(pushes(ix[1], ix[2])), states=states,
                             random=mask[1].nonzero().flatten().tolist()))
    return examples


@torch.no_grad()
def replay(seed, report, weights):
    encoder = frozen_encoder()[0]
    groups = []
    for i, row in enumerate(report["groups"]):
        net = frozen_gru(weights["varied"] if i else None)
        probe = reader().eval()
        probe.load_state_dict(weights["probes"][i])
        examples = demo(encoder, net, probe, torch.tensor(row["top"]), seed)
        groups.append(dict(row, examples=examples))
    return dict(report, seed=seed, groups=groups)


def run_experiment(seed):
    torch.set_num_threads(2)
    saved = json.loads((RUNS / "lesson21.json").read_text("utf8"))
    return replay(seed, saved, torch.load(WEIGHTS, map_location="cpu", weights_only=True))
