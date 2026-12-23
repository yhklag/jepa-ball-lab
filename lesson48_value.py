"""第48课。学习同一前缀后不同动作与后续策略组合的终局价值。"""
import json

import torch
from torch import nn

from experiment import RUNS
from lesson47_value import estimate, protection, take

WEIGHTS = RUNS / "lesson48_value.json"
POLICIES = ("旧策略", "新策略", "逐推审查", "整局锁定", "意图记忆", "动作依赖", "新证据切换")


def visible(data):
    """隔开裁判、场地编号和未来分支。后续所有函数在各自的前缀内计算。"""
    return {f"{name}{i}": data[f"{name}{i}"] for name in ("x", "c", "v") for i in range(3)}


def observed(x, stage):
    """与上次观察相比，五种解释的概率迁移了多少？是否新定位或已进球？"""
    early = x["x1"][:, :, 0, 15:]
    if stage == 1:
        prob = early[..., :5]
        prior = early.new_tensor([.25, .125, .125, .25, .25])
        located, hit = early[..., 5], early[..., 6]
    else:
        late = x["x2"][:, :, :, 0, 8:]
        prob, prior = late[..., :5], early[:, :, None, :5]
        located = (late[..., 5]-early[:, :, None, 5]).relu()
        hit = (late[..., 7]-early[:, :, None, 6]).relu()
    tv = .5*(prob-prior).abs().sum(-1)
    evidence = torch.maximum(tv, torch.maximum(located, hit)).clamp_max(1)
    return evidence, tv, located, hit


def history(x, stage):
    # 当前分支实际执行的首推及其预期定位、区分效果。第48帧再携带第二推的预期。
    opening = x["x0"][..., :13]
    if stage == 1:
        return opening
    mid = x["x1"]
    return torch.cat([opening.unsqueeze(2).expand(-1, -1, 3, -1), mid], -1)


def inputs(x, stage, memory):
    """三个当前动作都参与训练。第二推之后还要区分哪个控制器负责末推。"""
    current = x[f"x{stage}"]
    ident = torch.eye(3).expand(*current.shape[:-1], 3)
    fields = [current, ident]
    past = history(x, stage)
    if not memory:
        past = torch.zeros_like(past)
    fields.append(past.unsqueeze(-2).expand(*current.shape[:-1], -1))
    return torch.cat(fields, -1)


def targets(data, stage):
    # 保留第三推实际执行的结果，不能从三个结局里挑最好的回传。
    y = torch.stack([data["strict"], data["hit"]], -1).float()
    if stage == 2:
        return y.unsqueeze(-2)
    last = data["c2"][..., :2]
    return y.gather(-2, last[..., None].expand(*last.shape, 2))


class Continuation(nn.Module):
    def __init__(self, memory):
        super().__init__()
        self.memory = memory
        self.blocks = nn.ModuleList()
        for stage, size in enumerate((44, 61), 1):
            self.register_buffer(f"mean{stage}", torch.zeros(size))
            self.register_buffer(f"std{stage}", torch.ones(size))
            self.blocks.append(nn.Sequential(nn.Linear(size, 48), nn.SiLU(), nn.Linear(48, 32),
                                              nn.SiLU(), nn.Linear(32, 4 if stage == 1 else 2)))

    def forward(self, z, stage):
        mu, std = getattr(self, f"mean{stage}"), getattr(self, f"std{stage}")
        z = ((z-mu)/std).clamp(-5, 5)
        return self.blocks[stage-1](z).unflatten(-1, (-1, 2))

    @torch.no_grad()
    def values(self, x, stage):
        return self(inputs(x, stage, self.memory), stage).sigmoid()


def train(data, memory=True):
    torch.manual_seed(480)
    model = Continuation(memory)
    for stage in (1, 2):
        z = inputs(data, stage, memory).flatten(0, stage)
        y = targets(data, stage).flatten(0, stage)
        getattr(model, f"mean{stage}").copy_(z.mean((0, 1)))
        getattr(model, f"std{stage}").copy_(z.std((0, 1)).clamp_min(.04))
        opt = torch.optim.AdamW(model.blocks[stage-1].parameters(), lr=.004, weight_decay=.03)
        for _ in range(22):
            for idx in torch.randperm(len(z)).split(512):
                q = model(z[idx], stage)
                truth = y[idx]
                loss = nn.functional.binary_cross_entropy_with_logits(q, truth)
                # 同一前缀下再拟合各组合相对于均值的差额，强调选路而非场地难度。
                err = (q.sigmoid()-truth).flatten(1, 2)
                loss += (err-err.mean(1, keepdim=True)).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    return model.eval()


def compare(q, choices, stage):
    """各自执行剩余计划时，新策略减旧策略。第二推只比较实际可达的两套组合。"""
    old = take(q[..., 0, :], choices[..., 0])
    new = take(q[..., 1 if stage == 1 else 0, :], choices[..., 1])
    return new-old


def apply_plan(choice, source):
    return choice.gather(-1, source.unsqueeze(-1)).squeeze(-1)


def initial(x):
    # 两个控制器提议相同时不宣称有切换，平局保留旧策略。
    c = x["c0"]
    return (c[:, 5] != c[:, 0]).long()


def commitment(x, stage):
    """锁定方向的理由。预期定位或区分效果越强、尚未完成时越倾向给计划一次机会。"""
    if stage == 1:
        a = x["x0"]
        located = x["x1"][:, :, 0, 20]
        strength = torch.stack([a[..., 1], a[..., 3]], -1)
        return .5+(1-located[..., None])*strength
    b = x["x1"]
    # 上一步实际动作的排除反例与提前得分预期，以及第48帧是否还有相应任务。
    pending, reached = x["x2"][..., 0, 14], x["x2"][..., 0, 15]
    value = .5+.5*(b[..., 0]*pending+b[..., 5]*(1-reached))
    return value[..., None].expand(*value.shape, 2)


def predictions(x, model):
    result = []
    for stage in (1, 2):
        options = x[f"c{stage}"]
        diff = compare(model.values(x, stage), options, stage)
        evidence, tv, located, hit = observed(x, stage)
        result.append(dict(diff=diff, evidence=evidence, tv=tv, located=located, hit=hit,
                           commitment=commitment(x, stage)))
    return result


def switch(before, options, change, cutoff, permitted):
    move = (options[..., 0] != options[..., 1]) & (change > cutoff) & permitted
    return torch.where(move, 1-before, before)


def stage_decision(x, pred, stage, before, group, settings):
    c = x[f"c{stage}"]
    sign = 1.-2.*before
    intent = apply_plan(pred["commitment"], before)
    if group == 4:
        gain, loss, hit, _, margin = estimate(x[f"v{stage}"], stage, 5)
        margin -= protection(loss, hit, settings["fee"])
        diff = torch.stack([gain-loss, hit], -1)
        cutoff = .01*intent
    else:
        diff = pred["diff"]
        margin = diff[..., 0]+settings["goal"]*diff[..., 1]
        cutoff = settings["margin"]*intent
    score = sign*margin
    allowed = pred["evidence"] >= settings["evidence"] if group == 6 else True
    after = switch(before, c, score, cutoff, allowed)
    return after, sign[..., None]*diff, score, cutoff


def carry(source, options):
    return source.unsqueeze(-1).expand(options.shape[:-1])


def run(x, pred, settings, detail=False):
    """七组在每个前缀上分别决策。记忆只沿该分支从前向后传递。"""
    root = initial(x)
    zero = torch.zeros_like(root)
    src = [zero, zero+1]+[root]*5
    first = x["c0"]
    out = dict(c0=torch.stack([apply_plan(first, a) for a in src], -1))
    trace = [dict(source=torch.stack(src, -1))]
    for stage, info in enumerate(pred, 1):
        options = x[f"c{stage}"]
        incoming = [carry(source, options) for source in src]
        different = options[..., 0] != options[..., 1]
        current = torch.where(different, (options[..., 5] != options[..., 0]).long(), incoming[2])
        src = [incoming[0], incoming[1], current, incoming[3]]
        details = {}
        for group in range(4, 7):
            a, diff, score, threshold = stage_decision(x, info, stage, incoming[group], group, settings)
            src.append(a)
            if detail:
                details[group] = dict(diff=diff, score=score, threshold=threshold)
        out[f"c{stage}"] = torch.stack([apply_plan(options, a) for a in src], -1)
        trace.append(dict(source=torch.stack(src, -1), before=torch.stack(incoming, -1), details=details))
    for stage in range(3):
        out[f"source{stage}"] = trace[stage]["source"]
    return (out, trace) if detail else out


def save(model, settings):
    weights = {k: v.tolist() for k, v in model.state_dict().items()}
    WEIGHTS.write_text(json.dumps(dict(weights=weights, settings=settings), allow_nan=False,
                                  separators=(",", ":")), "utf8")


def load():
    payload = json.loads(WEIGHTS.read_text("utf8"))
    model = Continuation(True)
    model.load_state_dict({k: torch.tensor(v) for k, v in payload["weights"].items()})
    return model.eval(), payload["settings"]


def calibrate(model, data, fee, n):
    """在独立开场上校准目标权重、切换成本和证据门槛。"""
    x = visible(data)
    pred = predictions(x, model)
    rows = torch.arange(len(data["strict"]))
    root = initial(x)
    a = x["c0"][:, 5]

    def labels(group):
        f = x["c0"][:, group]
        b = x["c1"][rows, f, group]
        c = x["c2"][rows, f, b, group]
        return data["strict"][rows, f, b, c]

    old, new = labels(0), labels(1)
    count = len(rows)//6
    grid = []
    for goal in (.015, .025, .04, .06, .09, .12, .18, .25):
        for margin in (0., .005, .01, .02, .04, .08):
            for evidence in (.04, .10, .16, .25, .40, .60, .80):
                config = dict(goal=goal, margin=margin, evidence=evidence, fee=fee)
                before = carry(root, x["c1"])
                mid = stage_decision(x, pred[0], 1, before, 6, config)[0]
                later = carry(mid, x["c2"])
                last = stage_decision(x, pred[1], 2, later, 6, config)[0]
                b = apply_plan(x["c1"], mid)[rows, a]
                c = apply_plan(x["c2"], last)[rows, a, b]
                idx = rows, a, b, c
                strict = data["strict"][idx]
                near = data["kind"][idx].view(-1, 6, n)[:, 5]
                hit = data["hit"][idx].view(-1, 6, n).sum((0, 2))
                grid.append(dict(settings=config, strict=int(strict.sum()), lost=int((old & ~strict).sum()),
                                 broken=int((old & new & ~strict).sum()), hits=int(hit.sum()),
                                 worst=int(hit.min()), falsePause=int((near == 4).sum())))

    def key(row):
        return (-max(0, row["falsePause"]-.05*count), -max(0, .57*count-row["worst"]),
                -max(0, row["lost"]-.06*count), row["strict"], -row["broken"],
                -row["lost"], row["hits"])

    return max(grid, key=key), grid
