"""第三十四课。分段拟合和八卡策略。写入、合并、拒收与检索只使用本轮及更早的观测。"""
import math

import torch

from lesson33_memory import CAPACITY, WINDOW, codes, fit, recent, trust
from lesson34_track import track

METHODS = ("旧检测·存满停", "趋势·存满停", "分段·存满停", "最早淘汰",
           "最少使用", "近似合并", "贡献筛选", "合并与筛选")


def previous(x):
    return torch.cat([torch.zeros_like(x[:1]), x[:-1]])


def segment(bits, response):
    """比较一份灯码分布与两份独立分布的边际似然。只给最近九轮找一个切点。"""
    code = codes(bits)
    pairs = torch.arange(len(bits), device=bits.device)[:, None] % 3
    eye = torch.eye(24, device=bits.device)
    events = eye[8*pairs+code].unflatten(-1, (3, 8))
    # 历史倒序，候选长度 1..9 的计数一次求出。检测时合并三种副门对。
    window = torch.nn.functional.pad(events, (0, 0, 0, 0, 0, 0, WINDOW-1, 0))
    counts = window.unfold(0, WINDOW, 1).flip(-1).cumsum(-1)
    total = counts.sum(2)

    def evidence(x):
        # 八个灯码各 1/4 票的对称 Dirichlet 先验，计算有序灯码序列的概率。
        norm = (2+x.sum(2)).lgamma()
        return ((x+.25).lgamma()-math.lgamma(.25)).sum(2)-norm

    tail = total[..., :-1]
    all_nine = total[..., -1:]
    factor = evidence(tail) + evidence(all_nine-tail) - evidence(all_nine)
    best, width = factor.max(-1)
    cut = torch.where(best >= math.log(3), width+1, WINDOW)
    cut[:WINDOW-1] = WINDOW
    # 改用截断后的片段重新估计灯码和追球响应，禁止混用早于切点的样本。
    hist = counts.gather(-1, (cut-1)[..., None, None, None].expand(-1, -1, 3, 8, 1))[..., 0]
    hist = .25 + .5*(hist+hist.sum(2, keepdim=True))
    resp = response / response.sum(-1, keepdim=True)
    main = torch.stack([~bits[..., 0], bits[..., 0]], -1)
    sums = (main[..., None]*resp[:, :, None]).cumsum(0)
    padded = torch.cat([torch.zeros_like(sums[:1]), sums])
    start = (torch.arange(len(bits), device=bits.device)[:, None]+1-cut).clamp_min(0)
    weights = (sums-padded[start, torch.arange(bits.size(1), device=bits.device)]).clamp_min(0)
    weights += 1/response.size(-1)
    weights[..., 0, 1] += 1
    weights[..., 1, 0] += 1
    return cut, hist/hist.sum(-1, keepdim=True), weights/weights.sum(-1, keepdim=True)


def forecasts(data, cal):
    bits, table = data["bits"], data["table"]
    gate = trust(bits, cal)
    evidence = torch.where(data["hit"][..., None, None, :], table, 1-table).cumprod(-1)
    response = evidence[..., -1].mean(2)
    raw_lamp, raw_sensor = fit(bits, response)
    cut, lamp, sensor = segment(bits, response)
    # 临时模型只取截至上轮的窗口，第一轮完全均匀。
    code = codes(bits)
    pair = torch.arange(len(bits), device=bits.device)[:, None] % 3
    rig = torch.arange(bits.size(1), device=bits.device)
    p = previous(raw_lamp)[torch.arange(len(bits), device=bits.device)[:, None], rig, pair, code]
    s = previous(raw_sensor)[torch.arange(len(bits), device=bits.device)[:, None], rig, bits[..., 0].long()]
    p[0], s[0] = 1/8, 1/response.size(-1)
    weights = torch.stack([torch.nn.functional.pad(gate["sensor"], (0, 4)), s], 2)
    joint = .5*(weights[..., None, :, None]*evidence[:, :, None]).sum(-2)
    post = joint[..., 1, :]/joint.sum(-2)
    base, challenge = (joint[..., -1].sum(-1)*torch.stack([gate["prob"], p], 2)).unbind(2)
    log = track(data, cal, base, challenge)
    old = previous(log["oldAlarm"])
    moving = previous(log["select"])
    fallback = torch.where(old, challenge, base)
    fallback_post = torch.where(old[..., None], post[:, :, 1], post[:, :, 0])
    # 两类备选预测。各组的旧卡都要用建档后的新测量竞争。
    default = torch.stack([fallback, torch.where(moving, log["moving"], fallback)], 2)
    decision = torch.stack([fallback_post, torch.where(moving[..., None],
                                                       log["trendPost"], fallback_post)], 2)
    return log, dict(default=default, decision=decision, code=code, evidence=evidence,
                     response=response, cut=cut, lamp=torch.stack([raw_lamp, lamp], 2),
                     sensor=torch.stack([raw_sensor, sensor], 2),
                     baseline=recent(torch.stack([base, challenge], -1).log(), 3).amax(-1))


def manage(log, f):
    """所有策略共用读数，独立维护八个卡槽。日志只作回放，不参与策略更新。"""
    n = f["code"].size(1)
    device = f["code"].device
    methods = torch.arange(len(METHODS), device=device)[None, :]
    variant = (methods > 0).long()
    split = (methods > 1).long()
    can_merge = (methods == 5) | (methods == 7)
    rigs = torch.arange(n, device=device)[:, None]
    slots = torch.arange(CAPACITY, device=device)
    shape = (n, len(METHODS), CAPACITY)
    lamps = f["lamp"].new_full((*shape, 3, 8), 1/8)
    models = f["sensor"].new_full((*shape, 2, 10), .1)
    born = torch.full(shape, -1, device=device, dtype=torch.long)
    calls = torch.zeros_like(born)
    value = torch.zeros_like(born, dtype=torch.float)
    last = torch.full((n, 2), -WINDOW, device=device, dtype=torch.long)
    used = torch.zeros_like(born[..., 0])
    history, evidence = [], []
    signals = torch.stack([log["oldAlarm"], log["alarm"]], 2)
    threshold = torch.stack([f["baseline"], torch.maximum(
        f["baseline"], recent(f["default"][..., 1].log(), 3))], 2)
    for t, code in enumerate(f["code"]):
        # 读前调用已由上一轮冻结。三次追球使用同一套仪器响应。
        p = lamps[rigs[:, :, None], methods[..., None], slots, t % 3, code[:, None, None]]
        s = models[rigs[:, :, None], methods[..., None], slots, (code//4)[:, None, None]]
        joint = p*(s*f["response"][t, :, None, None, :]).sum(-1)
        fallback = f["default"][t, :, variant[0]]
        index = (used-1).clamp_min(0)
        chosen = s[rigs, methods, index]
        mass = (chosen[..., None, :, None]*f["evidence"][t, :, None]).sum(-2)
        prob = torch.where(used > 0, joint[rigs, methods, index], fallback)
        post = torch.where((used > 0)[..., None], mass[..., 1, :]/mass.sum(-2),
                           f["decision"][t, :, variant[0]])
        # 一次调用贡献等于其相对当轮不查卡时的对数收益，错得越自信扣分越多。
        accessed = (used[..., None] == slots+1)
        calls = calls + accessed
        value = .995*value + accessed*(joint.log()-fallback.log()[..., None])
        evidence.append(joint.log())
        if len(evidence) > 3:
            evidence.pop(0)
        lead = sum(evidence)-threshold[t, :, variant[0], None]
        # 机会由公共警报与九轮冷却决定，不随各组是否调卡而变化。
        offer = signals[t] & (t-last >= WINDOW) & (t >= WINDOW-1)
        last = torch.where(offer, t, last)
        candidate = offer[:, variant[0]]
        width = torch.where(split.bool(), f["cut"][t, :, None], WINDOW)
        lamp = f["lamp"][t, :, split[0]]
        sensor = f["sensor"][t, :, split[0]]
        # 总变差距离，对灯码与响应各取各自条件分布的平均。
        diff = (lamps-lamp[:, :, None]).abs().sum(-1).mean(-1)
        diff_sensor = (models-sensor[:, :, None]).abs().sum(-1).mean(-1)
        distance = .5*(.75*diff+.25*diff_sensor)
        occupied = born >= 0
        count = occupied.sum(-1)
        full = count == CAPACITY
        closest, near = distance.masked_fill(~occupied, torch.inf).min(-1)
        merge = can_merge & (closest < .18)
        # 最少调用并列时淘汰最早的。贡献组只在存在非正贡献卡时腾出满槽。
        oldest = born.argmin(-1)
        least = (calls*(len(signals)+1)+born).argmin(-1)
        low, weakest = value.min(-1)
        victim = torch.where(methods >= 6, weakest, torch.where(methods == 4, least, oldest))
        replace = (methods >= 3) & ((methods < 6) | (low <= 0))
        accept = candidate & (width >= 4) & (~full | merge | replace)
        target = torch.where(merge, near, torch.where(full, victim, count))
        action = torch.where(accept, torch.where(merge, 3, 1+full.long()), candidate.long()*4)
        event = dict(loss=-prob.log(), post=post, used=used, slot=accept*(target+1),
                     action=action, span=accept*width, oldOffer=offer[:, 0], offer=offer[:, 1])
        history.append(event)
        # 合并会改变卡片的预测分布，和替换一样，需重新积累三轮独立证据再启用。
        write = accept[..., None] & (slots == target[..., None])
        fresh = write & ~merge[..., None]
        alpha = torch.where(fresh, 1., .5*write)[..., None, None]
        lamps = torch.lerp(lamps, lamp[:, :, None], alpha)
        models = torch.lerp(models, sensor[:, :, None], alpha)
        born = torch.where(write, t, born)
        calls = calls.masked_fill(fresh, 0)
        value = torch.where(write, torch.where(fresh, 0., .5*value), value)
        best, pick = lead.masked_fill((born < 0) | (t-born < 3), -torch.inf).max(-1)
        used = (best > math.log(2))*(pick+1)
    return {k: torch.stack([v[k] for v in history]) for k in history[0]}


def run_methods(data, cal):
    log, f = forecasts(data, cal)
    results = manage(log, f)
    p = results["post"][..., -1]
    answer = torch.where(p >= .88, 1, torch.where(p <= .12, 0, -1))
    return dict(results, answer=answer, cut=f["cut"], fallbackLoss=-f["default"].log(),
                noCard=f["decision"][..., 1, -1], **log)
