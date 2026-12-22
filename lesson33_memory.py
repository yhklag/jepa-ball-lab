"""第三十三课。只从付费读数学习。每条预测都在对应的测量进入记忆之前计分。"""
import math

import torch

from lesson32_memory import infer, likelihood


def codes(bits):
    return 4*bits[..., 0].long() + 2*bits[..., 1] + bits[..., 2]


def mix(a, b, weight):
    return torch.lerp(a, b, weight[..., None])


def trust(bits, cal):
    """两套原过滤器各自独立运行。读前看历史成绩，读后按本次似然修正责任。"""
    cold, warm = (infer(bits, cal, i) for i in (3, 4))
    rates = likelihood(cal, bits.device).mean(-1)
    pairs = torch.arange(len(bits), device=bits.device)[:, None] % 3
    like = rates[pairs, codes(bits)]
    a, b = ((branch["prior"]*like).sum(-1) for branch in (cold, warm))
    score = torch.zeros_like(a[0])
    weights = []
    for advantage in b.log() - a.log():
        weights.append(score.sigmoid())
        score = .9*score + advantage
    weight = torch.stack(weights)
    prob = (1-weight)*a + weight*b
    updated = weight*b/prob
    return dict(cold=cold, warm=warm, weight=weight, prob=prob, a=a, b=b,
                post=mix(cold["post"], warm["post"], updated),
                equal=mix(cold["post"], warm["post"], b/(a+b)),
                sensor=mix(cold["sensor"], warm["sensor"], updated))


WINDOW, CAPACITY = 9, 8


def recent(x, width):
    """截至本周期（含）的滑窗和。"""
    total = x.cumsum(0)
    return torch.cat([total[:width], total[width:]-total[:-width]])


def fit(bits, response):
    """拟合最近九局的灯码分布与给定主门灯号的响应混合。输出在下一个周期才可用。"""
    code = codes(bits)
    pairs = torch.arange(len(bits), device=bits.device) % 3
    events = torch.nn.functional.one_hot(8*pairs[:, None] + code, 24).float().unflatten(-1, (3, 8))
    counts = recent(events, WINDOW)
    # 同一对副门记一票，其他副门对的相同灯码只借半票，另加两票均匀平滑。
    hist = .25 + .5*(counts + counts.sum(-2, keepdim=True))
    lamps = hist / hist.sum(-1, keepdim=True)
    # 每局三次追球共用同一个未知球场。边缘化甲乙，给解释该局的响应基函数分配软计数。
    resp = response / response.sum(-1, keepdim=True)
    main = torch.nn.functional.one_hot(bits[..., 0].long(), 2).float()
    weights = recent(main[..., None]*resp[..., None, :], WINDOW).clamp_min(0)
    # 一票均匀先验，一票按主门灯号推测正常偏移。让稀疏样本仍保留其它可能。
    weights = weights + 1/response.size(-1)
    weights[..., 0, 1] += 1
    weights[..., 1, 0] += 1
    return lamps, weights / weights.sum(-1, keepdim=True)


def observe(bits, response, gate):
    """新卡只来自已付费历史。response 是三次追球在每种响应下的联合似然。"""
    lamps, sensors = fit(bits, response)
    code = codes(bits)
    main = bits[..., 0].long()
    n = bits.size(1)
    row = torch.arange(n, device=bits.device)
    # 为每台装置各建独立卡槽。空卡绝不参与决策，建档后参数冻结。
    library = lamps.new_full((n, CAPACITY, 3, 8), 1/8)
    models = sensors.new_full((n, CAPACITY, 2, response.size(-1)), 1/response.size(-1))
    born = torch.full_like(library[:, :, 0, 0], -100, dtype=torch.long)
    slot = torch.arange(CAPACITY, device=bits.device)
    gated = torch.nn.functional.pad(gate["sensor"], (0, response.size(-1)-6))
    base = gate["prob"] * (response*gated).sum(-1)
    temporary = lamps.new_full((n, 3, 8), 1/8)
    model = models[:, 0].clone()
    alarm = torch.zeros(n, dtype=torch.bool, device=bits.device)
    advantage, evidence, log = [], [], []
    used = torch.zeros_like(row)
    for t in range(len(bits)):
        pair = t % 3
        # used 和 alarm 已在上轮结束时冻结。这里求各个预测分布给实际灯码的概率。
        p = temporary[row, pair, code[t]]
        s = model[row, main[t]]
        active = torch.where(alarm, p, gate["prob"][t])
        sensor = torch.where(alarm[:, None], s, gated[t])
        saved = library[row[:, None], slot, pair, code[t, :, None]]
        candidate = models[row[:, None], slot, main[t, :, None]]
        prob = torch.where(used > 0, saved[row, used-1], active)
        chosen = torch.where((used > 0)[:, None], candidate[row, used-1], sensor)
        # 至此才评分。临时模型赢过表内模型的近六轮联合证据达到四倍才报警。
        challenge = p*(s*response[t]).sum(-1)
        advantage.append(challenge.log()-base[t].log())
        score = sum(advantage[-6:])
        alarm = (score >= math.log(4)) & (t >= 5)
        # 卡片每次只用建档之后的测试数据评分。近三轮要同时胜过表内和临时模型。
        joint = saved*(candidate*response[t, :, None]).sum(-1)
        evidence.append(torch.cat([joint, base[t, :, None], challenge[:, None]], 1).log())
        recent_score = sum(evidence[-3:])
        lead = recent_score[:, :-2] - recent_score[:, -2:].amax(1, keepdim=True)
        best, index = lead.masked_fill((born < 0) | (t-born < 3), -torch.inf).max(1)
        recall = best > math.log(2)
        # 必须积满一窗；相邻建卡至少隔九轮；已能调用旧卡时不重复建卡。
        count = (born >= 0).sum(1)
        create = (alarm & ~recall & (t >= WINDOW-1) &
                  (count < CAPACITY) & (t-born.amax(1) >= WINDOW))
        new = create[:, None] & (slot == count[:, None])
        library = torch.where(new[..., None, None], lamps[t, :, None], library)
        models = torch.where(new[..., None, None], sensors[t, :, None], models)
        born = torch.where(new, t, born)
        log.append(dict(active=active, sensor=sensor, prob=prob, chosen=chosen, used=used,
                        created=create*(count+1), alarm=alarm, score=score, surprise=-base[t].log()))
        used = recall*(index+1)
        temporary, model = lamps[t], sensors[t]
    return {k: torch.stack([v[k] for v in log]) for k in log[0]}
