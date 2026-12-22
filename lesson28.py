"""第二十八课。检验测量能否消除平移歧义，再组合和选择独立光门实验。"""
import json
import math

import torch
from torch import nn

from experiment import RUNS
from lesson3 import generator
from lesson27 import instruments
from lesson27_world import COSTS
from lesson28_world import DESIGNS, FRAMES, NOVEL, RADIUS, SITES, scenes

WEIGHTS = RUNS / "lesson28.pt"
METHODS = ("校准固定", "随机组合", "锁方向", "锁时刻", "锁参照", "仅训练组合", "仅新组合",
           "随机有效组合", "主动组合")
THRESHOLD, MIN_GAIN = .90, .01
PRICE, LIMIT = 3, 3


def screen(external_marker, independent_b):
    """每轴未知量为模型偏移 u 和相机偏移 v。加入一行后两行行列式非零才增加秩。"""
    start = (1, -1)  # M-A
    rows = [(0, 1) if external_marker else (0, 0), (0, 0),
            (1, 0) if independent_b else start, start]
    useful = [i for i, (x, y) in enumerate(rows) if start[0] * y != start[1] * x]
    return min(useful, key=COSTS.__getitem__, default=None)


def nearer_b(m, a, b):
    """两相机都表态。B 更靠近 M 时判相机 A 偏，反之判模型偏。"""
    return (m - b).mean(-2).norm(dim=-1) < (a - b).mean(-2).norm(dim=-1)


def hypotheses(m, a, b, predicted):
    # 输出顺序为甲、乙。乙将两台相机当成同一坐标源，不把它们当两份独立投票。
    delta = (m - (a + b) / 2).mean(1)
    paths = torch.stack([predicted - delta[:, None, None], predicted], 1)
    return delta, paths


def margins(paths):
    d, t, r = DESIGNS.to(paths.device).T
    frame = paths.new_tensor(FRAMES, dtype=torch.long)[t] - 32
    distance = (paths[:, :, d, frame] - paths.new_tensor(SITES)[r]).norm(dim=-1)
    return RADIUS - distance


class Gate(nn.Module):
    """从模拟测量学习不同提前量的响应曲线。每个时刻一个截距和正斜率。"""
    def __init__(self):
        super().__init__()
        self.log_slope = nn.Parameter(torch.zeros(len(FRAMES)))
        self.intercept = nn.Parameter(torch.zeros(len(FRAMES)))

    def forward(self, margin, times):
        return margin * self.log_slope.exp()[times] + self.intercept[times]


def probabilities(gate, paths):
    times = DESIGNS[:, 1].to(paths.device)
    return gate(margins(paths), times).sigmoid().clamp(.001, .999)


def entropy(p):
    return -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)) / math.log(2)


def gain(p, belief):
    # 观测前光门亮灭的熵，减去已知解释时仍然存在的亮灭噪声。
    a, b = p.unbind(1)
    w = belief[:, None]
    return (entropy((1 - w) * a + w * b) - (1 - w) * entropy(a) - w * entropy(b)).clamp_min(0)


def restrictions(device, locks):
    design = DESIGNS.to(device)
    seen = ~NOVEL.to(device)
    all_rows = torch.ones_like(seen)
    return torch.stack([all_rows, all_rows, *(design[:, j] == locks[j] for j in range(3)),
                        seen, ~seen, all_rows, all_rows])


def decide(belief):
    return torch.where(belief >= THRESHOLD, 1, torch.where(belief <= 1 - THRESHOLD, 0, -1))


def plan(p, belief, unused, random, method, fixed, step):
    """没有光门实测值、答案、物理坐标或隐藏位移参数。"""
    info = gain(p, belief)
    allowed = unused if method < 2 else unused & (info >= MIN_GAIN)
    if method == 0:
        pick = torch.full_like(belief, fixed[step], dtype=torch.long)
    else:
        score = random if method in (1, 7) else info
        pick = score.masked_fill(~allowed, -1).argmax(1)
    pick = torch.where((decide(belief) < 0) & allowed.any(1), pick, -1)
    return pick, info


def update(belief, rates, hit):
    like = torch.where(hit[:, None], rates, 1 - rates)
    b = belief * like[:, 1]
    return b / ((1 - belief) * like[:, 0] + b)


def follow(p, method, rule, random, read):
    """一行一个世界。先选，再通过回调读取本次付款的一个比特。"""
    rows = torch.arange(len(p), device=p.device)
    belief = p.new_full((len(p),), .5)
    allowed = restrictions(p.device, rule["locks"])[method]
    unused = allowed.expand(len(p), -1).clone()
    steps = []
    for step in range(LIMIT):
        pick, info = plan(p, belief, unused, random, method, rule["fixed"], step)
        live = rows[pick >= 0]
        action = pick[live]
        hit = read(live, action)
        rates = p[live, :, action]
        belief[live] = update(belief[live], rates, hit)
        unused[live, action] = False
        value = belief.new_zeros(len(p))
        value[live] = info[live, action]
        steps.append((pick, value, belief.clone()))
    return steps, decide(belief)


def diagnose(net, rule, m, a, b, predicted, read):
    """未知接线盲测。若 B 与 M 更接近，判 A 单偏。其余局用光门区分模型与共偏。"""
    alone = nearer_b(m, a, b)
    rows = torch.arange(len(m), device=m.device)[~alone]
    _, paths = hypotheses(m[rows], a[rows], b[rows], predicted[rows])
    p = probabilities(net, paths)
    _, answer = follow(p, len(METHODS) - 1, rule, None, lambda ix, j: read(rows[ix], j))
    result = torch.full_like(alone, 2, dtype=torch.long)
    result[rows] = answer
    return result


def simulate_methods(net, visible, hit, rule, seed):
    delta, paths = hypotheses(visible["m"], visible["a"], visible["b"], visible["predicted"])
    p = probabilities(net, paths)
    random = torch.rand(len(p), len(DESIGNS), generator=generator(seed + 28080000)).to(p.device)
    # 甲乙共用开场、推演概率和随机顺序。仅在读数揭晓时拆开。
    prior = p.repeat_interleave(2, 0)
    order = random.repeat_interleave(2, 0)
    tape = hit.flatten(0, 1)

    def read(rows, indices):
        return tape[rows, indices]

    logs = [follow(prior, i, rule, order, read) for i in range(len(METHODS))]
    return delta, paths, p, logs


@torch.no_grad()
def replay(seed, report, saved):
    torch.set_num_threads(2)
    net = Gate().eval()
    net.load_state_dict(saved["gate"])
    visible, exam = scenes(instruments("cpu"), 3, seed, "cpu")
    delta, paths, p, logs = simulate_methods(net, visible, exam["hit"], saved, seed)

    def xy(z):
        return z.double().numpy().round(5).tolist()

    examples = []
    for i in range(6):
        k, side = divmod(i, 2)
        runs = []
        for steps, answers in logs:
            trace = []
            for pick, info, belief in steps:
                j = int(pick[i])
                if j < 0:
                    break
                d, t, r = DESIGNS[j].tolist()
                trace.append(dict(dir=d, frame=FRAMES[t], site=r, novel=bool(NOVEL[j]),
                                  paths=xy(paths[k, :, d]), p=xy(p[k, :, j]), gain=float(info[i]),
                                  hit=bool(exam["hit"][k, side, j]), post=float(belief[i]),
                                  actual=xy(exam["physical"][k, side, j])))
            runs.append(dict(answer=int(answers[i]), posterior=float(steps[-1][2][i]),
                             cost=PRICE * len(trace), steps=trace))
        examples.append(dict(name=f"开场{'一二三'[k]} · {'甲乙'[side]}", truth=side,
                             m=xy(visible["m"][k]), a=xy(visible["a"][k]), b=xy(visible["b"][k]),
                             delta=xy(delta[k]), runs=runs))
    return dict(report, seed=seed, examples=examples)


def run_experiment(seed):
    report = json.loads((RUNS / "lesson28.json").read_text("utf8"))
    return replay(seed, report, torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
