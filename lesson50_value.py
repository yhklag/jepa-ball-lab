"""第50课。在已观察的前缀上估计两条路线的差额。裁判只给离线监督和评分。"""
import json

import torch
from torch import nn

import lesson48_value as prior
from experiment import RUNS
from lesson44_eval import N

WEIGHTS = RUNS / "lesson50_value.json"
POLICIES = ("第49课原计划", "旧控制器接手", "新控制器接手", "比较绝对价值", "学习改道净收益",
            "正常训练纠偏", "混合训练纠偏")


def review(model, settings, x, stage, owner):
    """复用第48课的逐阶段审查，不在第16帧读取末推特征。"""
    c = x[f"c{stage}"]
    pred = dict(diff=prior.compare(model.values(x, stage), c, stage),
                evidence=prior.observed(x, stage)[0], commitment=prior.commitment(x, stage))
    return prior.stage_decision(x, pred, stage, owner, 6, settings)[0]


@torch.no_grad()
def handoff(d, controller):
    # 第一推已经执行。只比较两位接手者，同一输入次序为保持、改道。
    x = {k: d[k][:, None] for k in ("x0", "x1", "c1")}
    base = review(*controller, x, 1, d["first"][:, None])[:, 0]
    ids = torch.arange(len(base))[:, None]
    pair = torch.stack([base, 1-base], 1)
    actions = d["c1"][ids, pair]
    routes = d["x1"][ids, actions]
    z = torch.cat([d["x0"], base[:, None], routes[:, 0], routes[:, 1, :15],
                   routes[:, 1, :15]-routes[:, 0, :15], torch.eye(3)[actions].flatten(1)], 1)
    return base, actions, z


@torch.no_grad()
def continuation(d, controller):
    # 两个执行分支独立地过第48帧。保留两种接手者各自的末推，替换第二推时也用得到。
    x = {k: d[k][:, None].expand(-1, 2, *d[k].shape[1:]) for k in ("x0", "x1")}
    x.update(x2=d["x2"], c2=d["c2"])
    choices = []
    for i in range(2):
        after = review(*controller, x, 2, torch.full_like(x["c2"][..., 0], i))
        choices.append(prior.apply_plan(x["c2"], after))
    return torch.stack(choices, -1)


def late_features(d, tails):
    # 每个前缀、每种接手者各有一个参照末推，独立预估三种替代方案的差额。
    actual = d["executed"]
    plan = d["planned"][:, None].expand_as(actual)
    late = d["x2"]
    z = torch.cat([late[..., :8].flatten(-2), late[..., 0, 8:], plan, actual], -1)
    return torch.cat([z.unsqueeze(-2).expand(*tails.shape, -1), torch.eye(3)[tails]], -1)


def paired(before, after):
    """输出严格获救、严格损失、进球新增、进球损失。平局四项皆零。"""
    change = after-before
    return torch.stack([change.relu(), (-change).relu()], -1).flatten(-2)


def labels(d, base, actions, tails):
    y = torch.stack([d["strict"], d["hit"]], -1).float()
    ids = torch.arange(len(base))[:, None]
    owners = torch.stack([base, 1-base], 1)
    end = tails[ids, 0, actions, owners]
    absolute = y[ids, 0, actions, end]
    diff = paired(absolute[:, 0], absolute[:, 1])
    ref = y.gather(-2, tails[..., None].expand(*tails.shape, 2))
    correction = paired(ref.unsqueeze(-2), y.unsqueeze(-3))
    return absolute.flatten(1), diff, correction


class Value(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32),
                                 nn.SiLU(), nn.Linear(32, outputs))

    def forward(self, x):
        return self.net(((x-self.mean)/self.std).clamp(-5, 5))


def fit(z, y, device):
    torch.manual_seed(500)
    model = Value(z.size(-1), y.size(-1)).to(device)
    z, y = z.to(device), y.to(device)
    model.mean.copy_(z.mean(0))
    model.std.copy_(z.std(0).clamp_min(.04))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    for _ in range(30):
        for idx in torch.randperm(len(y), device=device).split(512):
            loss = nn.functional.binary_cross_entropy_with_logits(model(z[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.cpu().eval()


def train(d, controller, device):
    base, actions, early = handoff(d, controller)
    tails = continuation(d, controller)
    late = late_features(d, tails)
    absolute, diff, correction = labels(d, base, actions, tails)
    models = [fit(early, y, device) for y in (absolute, diff)]
    # 等量样本、相同初值和步数。混合组每个开场随机取正常或受扰分支，六个世界同步。
    n = len(base)//6
    mixed = (torch.randperm(n, generator=torch.Generator().manual_seed(508)) % 2)
    mixed = mixed.view(-1, N).repeat_interleave(6, 0).flatten()
    for mode in (torch.zeros_like(mixed), mixed):
        idx = torch.arange(len(base)), mode
        models.append(fit(late[idx].flatten(0, 2), correction[idx].flatten(-2).flatten(0, 2), device))
    return nn.ModuleList(models).eval()


@torch.no_grad()
def predict(d, controller, nets):
    ref = next(nets.parameters())
    base, actions, early = handoff(d, controller)
    a, b = [m(early.to(ref)).sigmoid().cpu() for m in nets[:2]]
    tails = continuation(d, controller)
    late = late_features(d, tails).to(ref)
    u, v = [m(late).sigmoid().cpu().unflatten(-1, (3, 4)) for m in nets[2:]]
    return dict(base=base, actions=actions, tails=tails, absolute=a, delta=b, normal=u, mixed=v)


def value(p, goal):
    return p[..., 0]-p[..., 1]+goal*(p[..., 2]-p[..., 3])


def select(d, p, settings):
    base, tails = p["base"], p["tails"]
    a = p["absolute"]
    h1, h2 = settings
    absolute = a[:, 2]-a[:, 0]+h1["goal"]*(a[:, 3]-a[:, 1])
    score = value(p["delta"], h2["goal"])
    learned = torch.where(score > h2["threshold"], 1-base, base)
    zero = torch.zeros_like(base)
    owner = torch.stack([base, zero, zero+1, torch.where(absolute > h1["threshold"], 1-base, base),
                         learned, learned, learned], 1)
    mid = d["c1"].gather(1, owner)
    # [局，执行分支，第二推，策略]。执行回执有偏差才考虑最后一次纠偏。
    end = tails.gather(-1, owner[:, None, None, :].expand(*tails.shape[:3], -1))
    for i in (5, 6):
        corrected = tail_choices(d, p, i)
        end[..., i] = prior.apply_plan(corrected, learned[:, None, None].expand(*tails.shape[:3]))
    return dict(owner=owner, mid=mid, tail=end, score=score)


def tail_choices(d, p, group, protect=True):
    """按早先接手者分别重算末推，即使两者提议同一第二推，后续也可能分歧。"""
    end = p["tails"]
    if group < 5:
        return end
    missing = (d["executed"]-d["planned"][:, None]).abs().amax(-1) > 1e-6
    out = p["normal" if group == 5 else "mixed"]
    q = value(out, .15/.85)
    # 校准题显示单纯追求加权分会大量放弃取证。两组使用同一风险线。
    if protect:
        q[value(out, 0.) < -.002] = -1.
    # 不改变动作的价值严格为零，不让网络对该项的噪声触发重选。
    q.scatter_(-1, end[..., None], 0.)
    benefit, choice = q.max(-1)
    return torch.where(missing[..., None] & (benefit > .005), choice, end)


def calibrate(d, p, n):
    """两个接手网络各自在同一批校准开场上选门槛。只看正常执行，禁止测试集调参。"""
    grid = []
    idx = torch.arange(len(d["truth"]))
    count = len(idx)//6
    for goal in (.04, .08, .15/.85, .3):
        for threshold in (0., .002, .005, .01, .02, .04, .08):
            cfg = dict(goal=goal, threshold=threshold)
            plan = select(d, p, [cfg, cfg])
            for col in (3, 4):
                b = plan["mid"][:, col]
                c = plan["tail"][idx, 0, b, col]
                path = idx, 0, b, c
                ok = d["strict"][path]
                hits = d["hit"][path].view(-1, 6, n).sum((0, 2))
                fp = (d["kind"][path].view(-1, 6, n)[:, [0, 1, 2, 3, 5]] == 4).sum((0, 2))
                grid.append(dict(group=col, config=cfg, strict=int(ok.sum()), lost=int((d["old"] & ~ok).sum()),
                                 hits=int(hits.sum()), worst=int(hits.min()), falsePause=int(fp.max()),
                                 swaps=int((plan["owner"][:, col] != p["base"]).sum())))

    def key(r):
        return (-max(0, r["falsePause"]-.05*count), -max(0, .55*count-r["worst"]),
                -max(0, r["lost"]-20), r["strict"], -r["lost"], r["hits"])

    return [max((r for r in grid if r["group"] == i), key=key)["config"] for i in (3, 4)], grid


def save(nets, settings):
    payload = dict(settings=settings, weights=[{k: v.tolist() for k, v in m.state_dict().items()} for m in nets])
    WEIGHTS.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), "utf8")


def load():
    payload = json.loads(WEIGHTS.read_text("utf8"))
    nets = nn.ModuleList()
    for w in payload["weights"]:
        model = Value(len(w["mean"]), len(w["net.4.bias"]))
        model.load_state_dict({k: torch.tensor(v) for k, v in w.items()})
        nets.append(model)
    return nets.eval(), payload["settings"]
