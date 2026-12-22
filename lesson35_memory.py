"""第三十五课。七个正式卡位加一个候选位。冻结预测之后才能取得球路反馈。"""
import math

import torch

from lesson33_memory import recent
from lesson34_memory import forecasts, manage

METHODS = ("最早淘汰8", "上课合并8", "立即收7", "延迟收7", "试用", "试用＋拆分", "试用＋任务", "完整修复")
ACTIVE, DELAY = 7, 4


def records(f):
    """每条已购记录含一份灯码和追球响应软计数，按时间排序，短卡在左端补零。"""
    code, resp = f["code"], f["response"]
    pair = torch.arange(len(code), device=code.device)[:, None] % 3
    event = torch.eye(24, device=code.device)[pair*8+code]
    weight = resp/resp.sum(-1, keepdim=True)
    main = torch.stack([code < 4, code >= 4], 2)
    sample = torch.cat([event, (main[..., None]*weight[:, :, None]).flatten(2)], -1)
    pad = torch.nn.functional.pad(sample, (0, 0, 0, 0, 7, 0))
    window = pad.unfold(0, 8, 1).transpose(-1, -2)
    valid = torch.arange(7, -1, -1, device=code.device) < f["cut"][..., None]
    return window * valid[..., None]


def parameters(samples):
    """从单卡统计量计算三对副门灯码分布、主门亮暗条件下的响应权重。"""
    counts = samples.sum(-2)
    light = counts[..., :24].unflatten(-1, (3, 8))
    light = .25 + .5*(light+light.sum(-2, keepdim=True))
    sensor = counts[..., 24:].unflatten(-1, (2, 10)) + .1
    sensor[..., 0, 1] += 1
    sensor[..., 1, 0] += 1
    return light/light.sum(-1, keepdim=True), sensor/sensor.sum(-1, keepdim=True)


def predict(lamp, sensor, code, step, t):
    """给实际六位观测的概率和乙球路三次读数后的概率。卡片选择已在上轮锁定。"""
    rigs = torch.arange(len(code), device=code.device)
    light = lamp[rigs, ..., t % 3, code]
    weight = sensor[rigs, ..., code//4, :]
    expand = (len(code),)+(1,)*(weight.ndim-2)+step.shape[1:]
    joint = (weight[..., None, :, None]*step.view(expand)).sum(-2)
    return .5*light*joint[..., -1].sum(-1), joint[..., 1, :]/joint.sum(-2)


def review(f, offer, outcome, trace=False):
    """六个新策略独立保存七张正式卡。每台的五个试用组同时检验同一张候选卡。"""
    device = offer.device
    rigs = torch.arange(offer.size(1), device=device)[:, None]
    group = torch.arange(2, 8, device=device)[None, :]
    task = group >= 6
    repair = (group == 5) | (group == 7)
    slots = torch.arange(ACTIVE, device=device)
    shape = (offer.size(1), 6, ACTIVE)
    born = torch.full(shape, -1, device=device, dtype=torch.long)
    value = torch.zeros_like(born, dtype=torch.float)
    calls = torch.zeros_like(born)
    merged = torch.zeros_like(born, dtype=torch.bool)
    # 每个正式槽最多八条，合并后不留两张可另行检索的原卡副本。
    samples = value.new_zeros((*shape, 8, 44))
    lamps, sensors = parameters(samples)
    pending = value.new_zeros((len(rigs), 8, 44))
    start = torch.full_like(rigs, -1)
    gain = torch.zeros_like(value[..., 0])
    used = torch.zeros_like(born[..., 0])
    history, recent_log = [], []
    proposals = records(f)
    threshold = torch.maximum(f["baseline"], recent(f["default"][..., 1].log(), 3))
    for t, code in enumerate(f["code"]):
        default = f["default"][t, :, 1, None]
        ordinary = f["decision"][t, :, 1, None, :]
        step = f["evidence"][t]
        joint, paths = predict(lamps, sensors, code, step, t)
        index = (used-1).clamp_min(0)
        chosen = torch.where(used > 0, joint[rigs, group-2, index], default)
        post = torch.where((used > 0)[..., None], paths[rigs, group-2, index], ordinary)
        # 候选只能旁观。建档当轮不评分，四次分数只来自后续读数。
        trial_prob, trial_post = predict(*parameters(pending), code, step, t)
        loss = -chosen.log()
        record = dict(used=used, post=post, loss=loss)
        # 此处已经完成当局全部预测。只有任务组使用结局，不能据此改写刚刚提交的答案。
        y = outcome(t)[:, None]
        error = (post[..., -1]-y)**2
        gain_call = torch.where(task, (ordinary[..., -1]-y)**2-error, chosen.log()-default.log())
        called = used[..., None] == slots+1
        calls = calls+called
        value = .995*value + called*gain_call[..., None]
        recent_log.append(joint.log())
        if len(recent_log) > 3:
            recent_log.pop(0)
        lead = sum(recent_log)-threshold[t, :, None, None]
        begin = offer[t, :, None] & (f["cut"][t, :, None] >= 4)
        testing = (start >= 0) & (group > 2)
        finish = testing & (t-start == DELAY)
        trial_gain = torch.where(task, error-(trial_post[:, -1:]-y)**2,
                                 trial_prob[:, None].log()-chosen.log())
        gain = torch.where(testing, gain+trial_gain, 0.)
        age = torch.where(testing, t-start, torch.where(begin & (group > 2), 0, -1))
        pass_test = (group == 3) | (gain > 0)
        submit = (begin & (group == 2)) | (finish & pass_test)
        action = 4*(begin & (group > 2)).long()+5*(finish & ~pass_test).long()
        proposal = torch.where((group == 2)[..., None, None], proposals[t, :, None], pending[:, None])
        incoming, response = parameters(proposal)
        diff = (lamps-incoming[:, :, None]).abs().sum(-1).mean(-1)
        diff_sensor = (sensors-response[:, :, None]).abs().sum(-1).mean(-1)
        distance = .5*(.75*diff+.25*diff_sensor)
        available = born < 0
        best, near = distance.masked_fill(available, torch.inf).min(-1)
        combine = best < .18
        low, weakest = value.min(-1)
        empty = available.any(-1)
        free = available.long().argmax(-1)
        write = submit & (combine | empty | (low <= 0))
        target = torch.where(combine, near, torch.where(empty, free, weakest))
        action = torch.where(submit, torch.where(write, torch.where(combine, 3,
                             torch.where(empty, 1, 2)), 7), action)
        # 只审查本轮真正调用的合并卡。观察到两次以上调用且单轮、累计均受损才拆。
        bad = (called & merged & (calls >= 2) & (value < 0)).any(-1) & (gain_call < 0)
        split = repair & bad & (action == 0)
        other = value.masked_fill(called, torch.inf).argmin(-1)
        target = torch.where(split, torch.where(empty, free, other), target)
        action = torch.where(split, 6, action)
        source = split*used
        dest = torch.where(action == 4, 8, (write | split)*(target+1))
        # 分拆只对当前卡内八条记录动手。子卡分别取前后四条，另一槽满时计入淘汰。
        old = samples[rigs, group-2, index]
        match = samples[rigs, group-2, near]
        joined = torch.cat([match[..., 4:, :], proposal[..., 4:, :]], -2)
        zero = torch.zeros_like(old[..., :4, :])
        left = torch.cat([zero, old[..., :4, :]], -2)
        right = torch.cat([zero, old[..., 4:, :]], -2)
        replacement = torch.where(split[..., None, None], right,
                                  torch.where(combine[..., None, None], joined, proposal))
        change = (dest[..., None] == slots+1)
        origin = (source[..., None] == slots+1)
        reset = change | origin
        for mask, block in ((change, replacement), (origin, left)):
            samples = torch.where(mask[..., None, None], block[:, :, None], samples)
            a, b = parameters(block)
            lamps = torch.where(mask[..., None, None], a[:, :, None], lamps)
            sensors = torch.where(mask[..., None, None], b[:, :, None], sensors)
        born = torch.where(reset, t, born)
        merged = torch.where(reset, action[..., None] == 3, merged)
        calls = calls.masked_fill(reset, 0)
        value = value.masked_fill(reset, 0.)
        # 已失效的旧版证据不可算给新卡，末轮试用可以悬而未决。
        eligible = (born >= 0) & (t-born >= 3)
        score, pick = lead.masked_fill(~eligible, -torch.inf).max(-1)
        next_used = (score > math.log(2))*(pick+1)
        pending = torch.where(begin[..., None], proposals[t], pending)
        settled = (start >= 0) & (t-start == DELAY)
        pending = pending.masked_fill(settled[..., None], 0.)
        start = torch.where(begin, t, torch.where(settled, -1, start))
        record.update(action=action, source=source, slot=dest, trialAge=age, margin=gain)
        if trace:
            active = (start >= 0) & (group > 2)
            card = torch.stack([born+1, value, calls], -1)
            trial = torch.stack([active*(start+1), active*gain, active*0], -1)
            record["cards"] = torch.cat([card, trial[..., None, :]], 2)
        history.append(record)
        used = next_used
    return {k: torch.stack([r[k] for r in history]) for k in history[0]}


def run_methods(data, cal, outcome, trace=False):
    status, f = forecasts(data, cal)
    old = manage(status, f)
    new = review(f, old["offer"], outcome, trace)
    cols = [3, 7]  # 第 34 课的原始淘汰最早、合并与筛选，不改变实现。
    result = {k: torch.cat([old[k][:, :, cols], new[k]], 2)
              for k in ("used", "loss", "post", "action", "slot")}
    # 第 34 课事件 4 表示拒收，本课统一用 7。
    result["action"][..., :2].masked_fill_(result["action"][..., :2] == 4, 7)
    for k in ("source", "trialAge", "margin"):
        result[k] = torch.nn.functional.pad(new[k], (2, 0), value=-1 if k == "trialAge" else 0)
    if trace:
        result["cards"] = new["cards"]
    p = result["post"][..., -1]
    result.update(answer=torch.where(p >= .88, 1, torch.where(p <= .12, 0, -1)),
                  span=f["cut"], offer=old["offer"], estimate=status["estimate"],
                  fallbackLoss=-f["default"][..., 1].log(), fallback=f["decision"][..., 1, -1])
    return result
