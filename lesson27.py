"""第二十七课。基于可见读数学习来源可靠度，按校准集的预计代价安排下一次试验。"""
import json

import torch
from torch import nn

from experiment import RUNS
from lesson3 import generator
from lesson21_world import DIRECTIONS, LEVELS
from lesson23_world import ACTIONS
from lesson25 import WEIGHTS as DYNAMICS
from lesson25 import frozen_encoder, frozen_gru, predictor
from lesson27_world import COSTS, LABELS, NAMES, PROBES, SOURCES, scenes

WEIGHTS = RUNS / "lesson27.pt"
THRESHOLD = .90
METHODS = ("直接强猜", "直接暂缓", "固定顺序", "随机顺序", "主动选择", "全部测量")
FULL = 15


def instruments(device):
    model = predictor().to(device).eval()
    model.load_state_dict(torch.load(DYNAMICS, map_location=device, weights_only=True))
    return frozen_encoder()[0].to(device), frozen_gru().to(device), model


def features(paths, reverse, alive, marker, ok):
    """各块仅由其指定来源生成。无绝对起点、未加故障的模型输出或模拟器真值。"""
    def rms(x):
        return x.square().mean((-1, -2)).sqrt()

    def single(x, up):
        v = x.diff(dim=1)
        return torch.stack([up.float(), rms(v), rms(v.diff(dim=1)), rms(v[:, :2]),
                            rms(v[:, 2:5]), rms(v[:, 5:]), v[:, 0].norm(dim=1),
                            (v[:, 1] - v[:, 0]).norm(dim=1)], 1)

    def compare(x, y, up, relative=False):
        # 运动计只有相对位移。消去双方的常数平移，比较形状和时序。
        if relative:
            x, y = x - x[:, :1], y - y[:, :1]
        d = x - y
        centred = d - d.mean(1, keepdim=True)
        vx, vy = x.diff(dim=1), y.diff(dim=1)
        gap = [rms(vx[:, k:] - vy[:, :-k]) for k in (1, 2, 3)]
        gap += [rms(vy[:, k:] - vx[:, :-k]) for k in (1, 2, 3)]
        stats = [rms(centred), rms(vx - vy), rms(d[:, -2:] - d[:, :2]), *gap]
        if not relative:
            stats += [d.mean(1).norm(dim=1), rms(d[:, :3]), rms(d[:, -3:])]
        return torch.stack(stats, 1) * up[:, None]

    m, a, b, d = paths.unbind(1)
    u, v, w, z = alive.unbind(1)
    r, s = reverse.unbind(1)
    blocks = {
        0: [single(m, u), single(a, v), compare(m, a, u & v)],
        1: [ok[:, None].float(), (marker - 6).norm(dim=1, keepdim=True) * ok[:, None]],
        2: [single(d, z), compare(m, d, u & z, True), compare(a, d, v & z, True)],
        4: [single(b, w), compare(m, b, u & w), compare(a, b, v & w)],
        6: [compare(b, d, w & z, True)],
        8: [single(r, u), single(s, v), compare(r, s, u & v)],
    }
    data, required = [], []
    for bit, group in blocks.items():
        block = torch.cat(group, 1)
        data.append(block)
        required.extend([bit] * block.size(1))
    # 第 0 块免费。掩码显式区分没有购买和购买后设备失效。
    masks = torch.arange(16, device=m.device)[:, None]
    need = torch.tensor(required, device=m.device)
    visible = (masks & need) == need
    flags = (masks & masks.new_tensor([1, 2, 4, 8])) > 0
    x = torch.cat(data, 1)
    return torch.cat([x[:, None] * visible, flags.expand(len(m), -1, -1)], 2)


def observations(batch):
    return features(*(batch[k] for k in ("paths", "reverse", "alive", "marker", "ok")))


def reader(width):
    return nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(),
                         nn.Linear(128, 4 * 5), nn.Unflatten(-1, (4, 5)))


def groups(probs):
    # 规划时只使用当前 JEPA 故障的最大概率类别与置信度档。
    confidence, guess = probs.max(-1)
    return guess * 4 + (confidence * 4).long().clamp_max(3)


def costs(device):
    return torch.tensor([sum(c for j, c in enumerate(COSTS) if mask & (1 << j))
                         for mask in range(16)], device=device, dtype=torch.float)


def policy(probs):
    """在独立校准开场上倒推代价。输入只有各证据组合下对 JEPA 的五类概率。"""
    key = groups(probs)
    done = probs.amax(-1) >= THRESHOLD
    rule = key.new_zeros((16, 20))
    value = probs.new_zeros((len(probs), 16))
    for mask in reversed(range(FULL)):
        choices = [j for j in range(4) if not mask & (1 << j)]
        future = torch.stack([COSTS[j] + value[:, mask | (1 << j)] for j in choices], 1)
        idx = key[:, mask]
        # 对相同诊断状态估计每种动作的后续代价。稀少档补入四条总体平均的伪样本。
        open_rows = (~done[:, mask]).float()[:, None]
        prior = (future * open_rows).sum(0) / open_rows.sum().clamp_min(1)
        totals = (4 * prior).repeat(20, 1).index_add_(0, idx, future * open_rows)
        rule[mask] = key.new_tensor(choices)[totals.argmin(1)]
        pick = totals.argmin(1)[idx, None]
        value[:, mask] = future.gather(1, pick).squeeze(1) * open_rows[:, 0]
    return rule


def choose(method, mask, current, rule, random_order):
    # 一旦买齐或已达标就停。未达标且无更多实验时返回未决。
    enough = current.amax(-1) >= THRESHOLD
    stop = (mask == FULL) | (enough & (method != 5)) | (method < 2)
    available = (mask[:, None] & mask.new_tensor([1, 2, 4, 8])) == 0
    rank = random_order if method == 3 else torch.arange(4, device=mask.device).expand_as(available)
    action = rank.masked_fill(~available, 9).argmin(1)
    if method == 4:
        action = rule[mask, groups(current)]
    return torch.where(stop, -1, action)


def follow(probs, method, rule, random_order):
    """只按当前已买的掩码读数取决策。整张潜在结果表仅用于配对回放。"""
    rows = torch.arange(len(probs), device=probs.device)
    mask = torch.zeros_like(rows)
    steps = [mask]
    for _ in PROBES:
        current = probs[rows, mask, 0]
        action = choose(method, mask, current, rule, random_order)
        mask = torch.where(action < 0, mask, mask | (1 << action.clamp_min(0)))
        steps.append(mask)
    last = probs[rows, mask, 0]
    confidence, answer = last.max(-1)
    return torch.stack(steps, 1), torch.where((method == 0) | (confidence >= THRESHOLD), answer, -1)


@torch.no_grad()
def replay(seed, report, saved):
    torch.set_num_threads(2)
    net = reader(saved["width"]).eval()
    net.load_state_dict(saved["net"])
    batch = scenes(*instruments("cpu"), len(NAMES), seed, "cpu", demo=True)
    probs = (net(observations(batch)) / saved["temp"]).softmax(-1)
    order = torch.rand(len(NAMES), 4, generator=generator(seed + 2)).argsort(1)
    order[2] = order[1]
    order[3] = order[1]
    outputs = [follow(probs, m, saved["rule"], order) for m in range(len(METHODS))]
    cost = costs("cpu")

    def coords(x):
        return x.double().numpy().round(5).tolist()

    def push(a):
        d, level = ACTIONS[a].tolist()
        return [DIRECTIONS[d], LEVELS[level]]

    examples = []
    for i, name in enumerate(NAMES):
        runs = []
        for masks, answer in outputs:
            steps = []
            before = 0
            for j, mask in enumerate(masks[i].tolist()):
                if j > 0 and mask == before:
                    break
                steps.append(dict(mask=mask, cost=int(cost[mask]), probe=(mask ^ before).bit_length() - 1,
                                  probs=coords(probs[i, mask]), answer=-1))
                before = mask
            steps[-1]["answer"] = int(answer[i])
            runs.append(steps)
        paths = [coords(p) if batch["alive"][i, j] else None
                 for j, p in enumerate(batch["paths"][i])]
        actual = batch["actual"][i]
        if paths[3]:
            paths[3] = coords(batch["paths"][i, 3] + actual[0, 0] - batch["paths"][i, 3, 0])
        reverse = [coords(p) if batch["alive"][i, j] else None
                   for j, p in enumerate(batch["reverse"][i])]
        examples.append(dict(name=name, action=push(batch["actions"][i, 0]),
                             reverse=push(batch["actions"][i, 1]), paths=paths, actual=coords(actual[0]),
                             reversePaths=reverse, reverseActual=coords(actual[1]), runs=runs,
                             marker=coords(batch["marker"][i]) if batch["ok"][i] else None,
                             truth=batch["truth"][i].tolist()))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    report = json.loads((RUNS / "lesson27.json").read_text("utf8"))
    return replay(seed, report, torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
