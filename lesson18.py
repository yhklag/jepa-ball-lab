"""第十八课。复位实验、旧假设的相容性、按观测扩展候选与独立置信度校准。"""
import json

import torch

import lesson17 as old
import lesson18_world as world
from experiment import RUNS, numbers
from lesson3 import generator
from lesson12 import information

LABELS = [*old.LABELS, "持续侧风", "暂时锁定"]
THRESHOLD = .005
BATCH = 48
EDGES = torch.tensor([0., .5, .7, .85, .95, .99, 1.])
CAL_SEED, EXAM_SEED = 1900000, 2800000


def extend():
    """在原四个法线角之间插值并向外探索，也允许每帧多一个竖直速度增量。"""
    angle = torch.tensor([-72., -64., -48., -40., -32., -16., -8., 8., 16., 32., 40., 48., 64., 72.])
    wind = torch.tensor([-.5, -.4, -.3, -.2, -.1, .1, .2, .3, .4, .5])
    values = torch.cat((angle, angle, wind))
    kinds = torch.cat((torch.zeros(2 * len(angle), dtype=torch.long), torch.full((len(wind),), 3)))
    times = torch.cat((torch.full((len(angle),), 2), torch.full((len(angle) + len(wind),), 3)))
    return kinds, times, values


def forecast(visible, spec):
    kinds, times, values = spec
    vertical = torch.where(kinds == 3, values, 0.)
    wind = torch.stack((torch.zeros_like(vertical), vertical), -1)
    paths = old.trajectories(*visible, kinds, times, values, wind)
    return paths, .99 * old.branch_likelihood(paths) + .01 / (old.UNSEEN + 1)


def first_plan(visible):
    paths, p = forecast(visible, old.hypotheses())
    prior = torch.full((len(paths), 3), 1 / 3)
    gain = information(prior, p.unflatten(2, (3, 8)).mean(3))
    return paths, p, gain[:, 1:].argmax(-1) + 1


def evidence(p, actions, readings):
    """同一个时刻、同一个参数要解释每次试验，禁止每次换一个最合意的参数。"""
    i = torch.arange(len(p))
    return torch.stack([p[i, a, :, r] for a, r in zip(actions, readings, strict=True)], -1)


def refine(spec, joint):
    """利用前两次观测，在各球最支持的角度和侧风附近分别生成细粒度候选。"""
    kinds, times, values = spec
    best = torch.stack([joint.masked_fill(kinds != k, -1).argmax(1) for k in (0, 3)], 1)
    centre = values[best]
    delta = torch.tensor([[-4., -2., 2., 4.], [-.05, -.025, .025, .05]])
    fine = (centre[..., None] + delta).flatten(1)[:, None, :]
    return (torch.tensor([0, 3]).repeat_interleave(4), times[best].repeat_interleave(4, 1)[:, None, :], fine)


def summarize(obs, kinds, enabled):
    """类间先验相等，类内对所有已启用的候选等权。最差一次的似然单独用来报警。"""
    fit = obs.amin(-1).masked_fill(~enabled, 0.).amax(1)
    joint = obs.prod(-1)
    members = torch.nn.functional.one_hot(kinds, 4).float() * enabled[..., None]
    votes = joint[..., None] * members
    totals = votes.sum(1)
    score = totals / members.sum(1).clamp_min(1.)
    posterior = score / score.sum(1, keepdim=True)
    conditional = votes / totals[:, None].clamp_min(1e-30)
    return posterior, fit, conditional


def probe(p, posterior, conditional, actions):
    # 一半权重留给反证，防止第一轮高票的解释支配所有后续动作。
    present = (posterior > 0).float()
    prior = .5 * posterior + .5 * present / present.sum(-1, keepdim=True)
    pred = torch.einsum("bako,bkc->baco", p, conditional)
    gain = information(prior, pred)
    unseen = (prior[:, None] * pred[..., -1]).sum(-1)
    score = gain - 1.25 * unseen
    score[:, 0] = -torch.inf
    score.scatter_(1, torch.stack(actions, 1), -torch.inf)
    return score.argmax(-1)


def combine(spec, new, n):
    def stack(a, b):
        if b.ndim == 3:
            return torch.cat((a.expand(n, 1, -1), b), -1)
        return torch.cat((a, b))
    return tuple(stack(a, b) for a, b in zip(spec, new, strict=True))


def investigate(visible, first, observe, random=None, demo=False):
    """observe 是唯一的观测入口。每次只能查询已选的那一推。"""
    paths, p, action = first
    spec = old.hypotheses()
    n = len(p)
    actions, readings, records = [], [], []
    expanded = torch.zeros(n, dtype=torch.bool)
    refined = torch.zeros_like(expanded)
    enabled = torch.ones(n, 24, dtype=torch.bool)
    weights = torch.ones(n, 24, 4)
    for turn in range(3):
        if demo:
            branches = examples(paths[0, action[0]], spec[0], weights[0], enabled[0])
            if turn:
                last_kind = int(records[-1]["belief"][0].argmax())
                prediction = p[0, action[0], weights[0, :, last_kind].argmax()]
        actions.append(action)
        readings.append(observe(action))
        obs = evidence(p, actions, readings)
        closed, old_fit, _ = summarize(obs[:, :24], spec[0][:24], enabled[:, :24])
        alarm = old_fit < THRESHOLD
        # 未露面会掩盖不同的解释，即使旧库满票也要复查。
        expanded = expanded | alarm | (readings[-1] == old.UNSEEN)
        if len(spec[0]) == 24 and expanded.any():
            new = extend()
            extra, q = forecast(visible, new)
            paths, p = torch.cat((paths, extra), 2), torch.cat((p, q), 2)
            spec = combine(spec, new, n)
            obs = evidence(p, actions, readings)
        if turn == 1 and expanded.any():
            refined = expanded.clone()
            new = refine(spec, obs.prod(-1))
            extra, q = forecast(visible, new)
            paths, p = torch.cat((paths, extra), 2), torch.cat((p, q), 2)
            spec = combine(spec, new, n)
            obs = evidence(p, actions, readings)
        # 同批其他球可能已触发扩展，逐球隔离候选的启用时刻。
        enabled = torch.cat((enabled[:, :24], expanded[:, None].expand(-1, p.shape[2] - 24)), 1)
        if refined.any():
            enabled[:, -8:] = refined[:, None]
        post, fit, weights = summarize(obs, spec[0], enabled)
        row = dict(action=action, reading=readings[-1], old=closed[:, :3], oldFit=old_fit,
                   alarm=alarm, expanded=expanded, belief=post, fit=fit, abstain=fit < THRESHOLD)
        if demo:
            row.update(branches=branches, proposal=describe(spec, post, weights),
                       count=int(enabled[0].sum()),
                       prediction=reading_text(int(prediction.argmax())) if turn else "",
                       verified=bool(prediction[readings[-1][0]] >= THRESHOLD) if turn else False)
        records.append(row)
        if turn < 2:
            if random is None:
                action = probe(p, post, weights, actions)
            else:
                scores = torch.rand(n, len(old.PUSHES), generator=random)
                scores[:, 0] = -1
                scores.scatter_(1, torch.stack(actions, 1), -1)
                action = scores.argmax(-1)
    return records


def examples(paths, kinds, weight, enabled):
    result = []
    for k in range(4):
        idx = torch.where((kinds == k) & enabled)[0]
        pick = idx[weight[idx, k].argsort(descending=True, stable=True)[:4]]
        result.append(numbers(paths[pick]))
    return result


def describe(spec, post, weights):
    k = int(post[0].argmax())
    j = int(weights[0, :, k].argmax())
    t = int(spec[1].flatten()[j])
    v = float(spec[2].flatten()[j])
    details = [f"挡板法线 {v:+.0f}°", f"反向倍率 {v:.2f}", f"阻力增加 {v * 100:.1f} 个百分点",
               f"竖直速度每帧增加 {v:+.3f} 像素/帧"]
    return f"第 {t} 帧末 · {LABELS[k]} · {details[k]}"


def trial(seed, n, demo=False):
    visible, hidden = world.scenes(n, seed)
    first = first_plan(visible)
    paths = world.play(hidden, old.PUSHES)
    i = torch.arange(n)

    def read(action):
        return old.camera(paths[i, action][:, None])[:, 0]

    active = investigate(visible, first, read, demo=demo)
    if demo:
        return active, hidden, paths
    random = investigate(visible, first, read, random=generator(5500000 + seed))
    return dict(truth=hidden[4], one=active[0]["old"].argmax(-1), fixed=active[-1]["old"].argmax(-1),
                active=decision(active[-1]), random=decision(random[-1]), alarm=active[-1]["alarm"],
                expanded=active[-1]["expanded"],
                oldFits=torch.stack([r["oldFit"] for r in active], 1),
                fits=torch.stack([r["fit"] for r in active], 1),
                raw=torch.stack([r["belief"].max(-1).values for r in active], 1),
                guess=torch.stack([r["belief"].argmax(-1) for r in active], 1))


def decision(row):
    return row["belief"].argmax(-1).masked_fill(row["abstain"], -1)


def collect(seed, batches):
    rows = [trial(seed + i, BATCH) for i in range(batches)]
    return {key: torch.cat([r[key] for r in rows]) for key in rows[0]}


def bucket(p):
    return torch.bucketize(p.contiguous(), EDGES[1:-1], right=True)


def calibrate(data):
    # 校准的是拒答前最高票的事件类型是否正确。每轮单独统计，未见过的桶返回 1/2。
    right = data["guess"] == data["truth"][:, None]
    result = []
    for k, score in enumerate(data["raw"].T):
        group = bucket(score)
        n = torch.bincount(group, minlength=len(EDGES) - 1)
        hits = torch.bincount(group[right[:, k]], minlength=len(EDGES) - 1)
        result.append(dict(n=n.tolist(), rate=numbers((hits + 1) / (n + 2))))
    return result


def mean(x):
    return float(x.float().mean()) if x.numel() else 0.


def calibration_report(data, table):
    y = (data["guess"][:, -1] == data["truth"]).float()
    raw = data["raw"][:, -1]
    adjusted = torch.tensor(table["rate"])[bucket(raw)]

    def ece(p):
        error = torch.zeros(len(EDGES) - 1).scatter_add_(0, bucket(p), p - y)
        return float(error.abs().sum() / len(y))

    bins = []
    for j, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        mask = bucket(raw) == j
        if mask.any():
            bins.append(dict(lo=float(lo), hi=float(hi), n=int(mask.sum()), raw=mean(raw[mask]),
                             calibrated=mean(adjusted[mask]), accuracy=mean(y[mask])))
    return dict(before=ece(raw), after=ece(adjusted), brierBefore=mean((raw - y).square()),
                brierAfter=mean((adjusted - y).square()), bins=bins)


def report(data, table, cal_n):
    truth = data["truth"]
    known, wind, other = truth < 3, truth == 3, truth == 4
    methods = {}
    for name in ("one", "fixed", "random", "active"):
        pred = data[name]
        correct = pred == torch.where(other, -1, truth)
        answered = pred != -1
        methods[name] = dict(accuracy=mean(correct), knownAcc=mean(correct[known]), windAcc=mean(correct[wind]),
                             reject=mean(~answered[other]), coverage=mean(answered),
                             acceptedAcc=mean(correct[answered]))
    alarm = data["alarm"]
    return dict(n=len(truth), calN=cal_n, known=int(known.sum()), wind=int(wind.sum()), other=int(other.sum()),
                methods=methods, detection=dict(recall=mean(alarm[~known]), falseAlarm=mean(alarm[known])),
                calibration=calibration_report(data, table[-1]))


def reading_text(code):
    if code == old.UNSEEN:
        return "截止仍未现身"
    t, cell = divmod(code, old.CELLS)
    side = "左" if cell < old.ROWS else "右"
    return f"第 {t + old.DECISION + 1} 帧 · {side}侧第 {cell % old.ROWS + 1} 格"


def replay(seed, table, exam):
    rows, hidden, paths = trial(seed, 1, demo=True)
    rounds = []
    for turn, row in enumerate(rows):
        j = int(row["action"][0])
        code = int(row["reading"][0])
        frame, cell = divmod(code, old.CELLS)
        seen = code != old.UNSEEN
        raw = row["belief"][0].max()
        b = int(bucket(raw))
        r = {key: value[0].tolist() if torch.is_tensor(value) else value for key, value in row.items()}
        reason = "沿用第十七课的推法，先在旧三类里最大化预期信息增益。" if not turn else (
            "复位后换方向或力度，优先区分现有解释，兼顾让球露面。用这次新读数检验上轮候选。")
        r.update(push=numbers(old.PUSHES[j]), actual=numbers(paths[0, j]),
                 visibleAt=frame + old.DECISION + 1 if seen else None,
                 side=("左" if cell < old.ROWS else "右") if seen else None,
                 band=cell % old.ROWS + 1 if seen else None, raw=float(raw),
                 calibrated=table[turn]["rate"][b], binN=table[turn]["n"][b], reason=reason)
        rounds.append(r)
    kind, when, value = int(hidden[4][0]), int(hidden[5][0]), float(hidden[6][0])
    detail = [f"法线角 {value:+.2f}°", f"反向倍率 {value:.3f}", f"增加 {100 * value:.2f} 个百分点",
              f"竖直速度每帧增加 {value:+.3f} 像素/帧", "球和推力一起延迟 5 帧"][kind]
    return dict(seed=seed, last=old.LAST, decision=old.DECISION, screen=old.SCREEN, size=old.SIZE,
                radius=old.RADIUS, labels=LABELS, truth=kind, eventFrame=when, truthText=detail,
                threshold=THRESHOLD, rounds=rounds, exam=exam, calibrationTable=table)


def run_experiment(seed):
    torch.set_num_threads(2)
    saved = json.loads((RUNS / "lesson18.json").read_text("utf8"))
    return replay(seed, saved["calibrationTable"], saved["exam"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    calibration = collect(CAL_SEED, 32)
    table = calibrate(calibration)
    exam = report(collect(EXAM_SEED, 64), table, len(calibration["truth"]))
    result = replay(1070, table, exam)
    (RUNS / "lesson18.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(exam)
