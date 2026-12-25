"""第四十三课。预演未来的相遇，联合约束两个端点和匀速速度。"""
from pathlib import Path

import torch

from lesson6 import step
from lesson36 import centers
from lesson36_world import limit
from lesson38_opencl import Planner
from lesson40_plan import information
from lesson40_world import offset
from lesson41_sense import draw
from lesson42_plan import candidates

POLICIES = ("上课基线", "联合搜索", "困难反例", "价值停止")
S = 32


class GPU(Planner):
    source = Path(__file__).with_name("lesson43_opencl.cl")
    channels = 4


def history_events(trace, walls):
    """在每个假想板位上重建相遇。首两段的最大水平路程分别为 33.6 与 112 格。"""
    px, py, vx, vy, _, hit = trace.unbind(-1)
    dt = (walls[..., :1]-px[:, None])/torch.where(vx == 0, 1., vx)[:, None]
    crossed = (dt > 0) & (dt <= 1) & (vx[:, None] != 0)
    crossed &= ((px+vx)[:, None]-walls[..., :1]).abs() > .0005
    crossed |= hit[:, None].bool()
    count = crossed.sum(-1, keepdim=True)
    # 第48帧的视觉估计偶尔连续报碰撞。保留全部观测，不截断，也不扩大常规 GPU 输入。
    width = max(8, int(count.max()))
    if trace.size(1) <= 16:
        assert width == 8  # 首推阶段的变时刻内核仍使用原格式
    idx = crossed.int().argsort(dim=-1, descending=True, stable=True)[..., :width]
    times = (dt+torch.arange(trace.size(1))).gather(2, idx).clamp_min(.00001)
    y = (py[:, None]+dt*vy[:, None]).gather(2, idx)
    times = torch.where(hit[:, None].expand_as(dt).gather(2, idx).bool(), times, -times)
    return torch.cat([walls, count.float(), torch.stack([times, y], -1).flatten(2)], 2)


def forecast(p, v, goal, packed, actions, start, gpu, *, slots=5):
    assert slots in (5, 17) and actions.size(1) % slots == 0
    count = actions.size(1)//slots
    if gpu is not None:
        if packed.size(-1) > 24:
            # 只将超出内核历史容量的行交给同一物理规则的 CPU 版本。
            long = (packed[..., 7] > 8).any(1)
            out = p.new_empty(len(p), actions.size(1), packed.size(1), 4)
            if (~long).any():
                out[~long] = forecast(p[~long], v[~long], goal[~long], packed[~long, :, :24],
                                      actions[~long], start, gpu, slots=slots)
            for ix in long.nonzero().flatten().split(2):
                if len(ix):
                    out[ix] = cpu_forecast(p[ix], v[ix], goal[ix], packed[ix], actions[ix], start, slots)
            return out
        extra = p.new_tensor([start, count]).expand(len(p), 1, 2)
        return gpu(p, v, goal, extra, actions, packed, True)
    return cpu_forecast(p, v, goal, packed, actions, start, slots)


def constraints(events, count):
    """CPU 重算两个方向上同时满足所有相遇的速度区间。"""
    n = int(count.max())
    time, y = events[..., :n, :].unbind(-1)
    valid = torch.arange(n) < count[..., None]
    t = time.abs().clamp_min(.00001)
    bounce = valid & (time > 0)
    lo = events.new_tensor([-.095, .062]).expand(*count.shape, 2)
    hi = events.new_tensor([-.062, .095]).expand_as(lo)
    for j in range(n):
        tj, yj = t[..., j, None], y[..., j, None]
        hit, miss = bounce[..., j, None], (valid & ~bounce)[..., j, None]
        lo = torch.where(hit, torch.maximum(lo, (yj-22.6)/tj), lo)
        hi = torch.where(hit, torch.minimum(hi, (yj-9.4)/tj), hi)
        upper = yj-tj*events.new_tensor([-.0785, .0785]) < 16
        lo = torch.where(miss & upper, torch.maximum(lo, (yj-10.6+1e-6)/tj), lo)
        hi = torch.where(miss & ~upper, torch.minimum(hi, (yj-21.4-1e-6)/tj), hi)
        dt = tj-t
        dy = (yj-y)[..., None]+torch.where(upper, 1e-6, -1e-6)[..., None, :]
        slope = dy/torch.where(dt == 0, 1., dt)[..., None]
        pair = (miss & bounce)[..., None]
        lower = upper[..., None, :] ^ (dt[..., None] < 0)
        lo = torch.maximum(lo, torch.where(pair & lower, slope, -torch.inf).amax(-2))
        hi = torch.minimum(hi, torch.where(pair & ~lower, slope, torch.inf).amin(-2))
    return (lo > hi).all(-1).float(), 1-(hi-lo).clamp_min(0).sum(-1)/.066


def cpu_forecast(p, v, goal, packed, actions, start, slots=5, *, wait=None, continuation=None):
    # 互动重算。只需对前半组的停顿假设求解匀速约束。
    n, a, k = len(p), actions.size(1), packed.size(1)
    side = k//2
    delay = (16//(slots-1))*(torch.arange(a)//(a//slots))[None] if wait is None else wait
    p, v = p[:, None, None], v[:, None, None]
    w = packed[:, None, :, :7]
    count = packed[:, None, :side, 7].long().expand(n, a, side).clone()
    width = (packed.size(-1)-8)//2
    events = p.new_zeros(n, a, side, width+8, 2)
    events[..., :width, :] = packed[:, None, :side, 8:].unflatten(-1, (width, 2))
    pattern = torch.zeros(n, a, k, dtype=torch.long)
    distances = []
    crossings = torch.zeros_like(pattern) if wait is not None else None
    steps = 48 if wait is not None and start == 0 else 32
    if continuation is not None:
        last, at, prior = continuation
        steps = 64
        distances = [d[:, None, None].expand(n, a, k) for d in prior.unbind(1)]
    for i in range(steps):
        v = v+actions[:, :, None]*(delay == i)[:, :, None, None]
        if continuation is not None and 32 <= i <= 48:
            u = last[:, :, None]
            if i == 32:
                aim = limit((goal[:, None, None]-p)/(-at).clamp_min(1)[..., None, None]-v)
                u = torch.where((at < 0)[..., None, None], aim, u)
            v = v+u*(at.clamp_min(0) == i-32)[..., None, None]
        vx = v[..., 0]
        dt = (w[..., 0]-p[..., 0])/torch.where(vx == 0, 1., vx)
        cross = (vx != 0) & (dt > 0) & (dt <= 1)
        t = start+i+dt
        y = p[..., 1]+dt*v[..., 1]
        shift = offset(w, t)
        hit = cross & (y >= w[..., 1]+shift) & (y <= w[..., 2]+shift)
        if crossings is not None:
            crossings += cross
        ix = cross[..., :side].nonzero(as_tuple=True)
        # 长历史回退到 CPU 时，后续相遇也可能多于八次。仅在即将写满时扩容。
        if ix[0].numel() and count[ix].max() >= events.size(-2):
            events = torch.cat([events, events.new_zeros(n, a, side, 8, 2)], -2)
        events[(*ix, count[ix])] = torch.stack([torch.where(hit[ix], t[ix], -t[ix]), y[ix]], -1)
        count[ix] += 1
        pattern |= hit.long() << (i//8)
        p = torch.stack([torch.where(hit, 2*w[..., 0]-p[..., 0], p[..., 0]), p[..., 1].expand_as(hit)], -1)
        v = torch.stack([torch.where(hit, -vx, vx), v[..., 1].expand_as(hit)], -1)
        p, v = step(p, v)
        distances.append((p-goal[:, None, None]).square().sum(-1))
    hold = torch.stack(distances, -1).unfold(-1, 3, 1).amax(-1).amin(-1).sqrt()
    reject, shrink = constraints(events, count)
    zeros = torch.zeros_like(reject)
    out = [hold, pattern.float(), torch.cat([reject, zeros], -1), torch.cat([shrink, zeros], -1)]
    if continuation is not None:
        out.append(v[..., 0].abs())
    elif crossings is not None:
        out.extend([crossings.float(), v[..., 0].abs()])
    return torch.stack(out, -1)


def plan(models, images, target, p, v, state, trace, policy, start, reached, gpu, *, pool=False):
    prob = state["prob"]
    kinds = torch.arange(5).expand_as(prob)
    pause, _ = draw(state, kinds == 4, S)
    other, _ = draw(state, kinds != 4, S)
    rivals = state["rivals"]
    other[:, :16] = torch.where((rivals[:, 0, 3] != 0)[:, None, None], rivals, other[:, :16])
    walls = torch.cat([pause, other], 1)
    goal = centers(target)
    packed = history_events(trace, walls)
    side = (torch.arange(2*S) < S).expand(len(p), -1)

    def rank(actions):
        table = forecast(p, v, goal, packed, actions, start, gpu)
        distance, pattern, rejects, narrow = table.unbind(-1)
        gain = information(pattern, side)
        direction = information(pattern, walls[..., 3] < 0)
        key = pattern.long()
        counts = pattern.new_zeros((*pattern.shape[:2], 16))
        votes = counts.scatter_add(-1, key, torch.ones_like(pattern))
        yes = counts.scatter_add(-1, key, side[:, None].float().expand_as(pattern))
        purity = (yes/votes.clamp_min(1)).gather(-1, key[..., :S])
        power = (rejects[..., :S]*purity).mean(-1)
        shrunk = narrow[..., :S].mean(-1)
        reward = (distance <= 2.9).float()
        hit = (.5*reward.mean(-1)+.5*reward[..., :S].mean(-1))*(~reached)[:, None]
        useful = power+.10*gain+.01*direction+.48*shrunk
        score = useful+.05*hit
        return score, gain, power, hit

    actions = candidates(models, images, target, p, v, walls, start)
    z = torch.quasirandom.SobolEngine(2, scramble=True, seed=433).draw(192)*2-1
    extra = limit(z*1.4)
    actions = torch.cat([actions, extra.expand(len(p), -1, -1)], 1).repeat(1, 5, 1)
    delta = torch.quasirandom.SobolEngine(2, scramble=True, seed=421).draw(24)*2-1
    delta *= torch.linspace(.008, .16, len(delta))[:, None]
    delta[0] = 0
    score, gain, power, hit = rank(actions)
    for count, scale in ((12, 1.), (6, .17)):
        best = score.unflatten(1, (5, -1)).topk(count, dim=2).indices
        # 同时保留每个施力时刻最利于进球的路线，避免在细搜中只剩探测方案。
        if start == 48:
            aim = (hit+.003*score).unflatten(1, (5, -1)).argmax(2, keepdim=True)
            best = torch.cat([best, aim], 2)
        keep = actions.unflatten(1, (5, -1)).gather(2, best[..., None].expand(-1, -1, -1, 2))
        actions = limit((keep[:, :, :, None]+delta*scale).reshape(len(p), -1, 2))
        score, gain, power, hit = rank(actions)
    choice = score.argmax(1)
    rows = torch.arange(len(p))
    stop = torch.zeros_like(reached)
    audit = {}
    if policy == 3 and start == 48:
        aim = (hit+.003*score).argmax(1)
        decision = .9*power+.1*gain
        evidence = (decision[rows, choice]-decision[rows, aim]).clamp_min(0)
        cost = (hit[rows, aim]-hit[rows, choice]).clamp_min(0)
        value = evidence-.20*cost
        stop = value < 0
        if pool:  # 下一课复用同一批候选，保留原策略两个动作和原判决。
            return dict(actions=actions, probe=choice, aim=aim, stop=stop, power=power,
                        hit=hit, gain=gain, packed=packed)
        choice = torch.where(stop, aim, choice)
        audit = dict(evidence=evidence, cost=cost, value=value)
    idx = rows, choice
    act = actions[idx]
    at = start+4*(choice//(actions.size(1)//5))
    return dict(action=act, at=at, decided=start, gain=gain[idx], stop=stop, **audit)
