"""第 42 课。用已经观测的相遇连续求解匀速反例，允许改变初始两端位置。"""
import torch


def _clip(lo, hi, y, t):
    """把速度 v 的可行区间与 y <= v*t 相交。"""
    if t > 0:
        return max(lo, y/t), hi
    if t < 0:
        return lo, min(hi, y/t)
    return (lo, hi) if y <= 0 else (1., 0.)


def _solve(hits, passes):
    # 将每个事件反推到第 0 帧：q = y - v*t。所有反弹都要在最大板内。
    lo, hi = -.095, .095
    for t, y in hits:
        lo, hi = _clip(lo, hi, y-22.6, t)
        lo, hi = _clip(lo, hi, 9.4-y, -t)
    spans = [[a, b] for a, b in ((lo, min(hi, -.062)), (max(lo, .062), hi)) if a <= b]
    for t, y in passes:
        # 最短可行板要覆盖 [10.6,21.4] 和所有反弹的 q。
        # 穿过时 q 必须在整个区间之上或之下。两支分别求交，再取并集。
        kept = []
        for sign, edge in ((1, 10.6), (-1, 21.4)):
            lower, upper = -.095, .095
            for t0, y0 in [(0., edge), *hits]:
                # 恰好碰到端点也会反弹，穿过须严格越界，留百万分之一格余量。
                lower, upper = _clip(lower, upper, sign*(y-y0)+1e-6, sign*(t-t0))
            for a, b in spans:
                left, right = max(a, lower), min(b, upper)
                if left <= right:
                    kept.append([left, right])
        spans = kept
        if not spans:
            break
    return sorted(spans)


def _example(x, spans, hits, passes):
    lo, hi = max(spans, key=lambda pair: pair[1]-pair[0])
    v = (lo+hi)/2
    # 端点也取可行范围的中点，避免把每次反弹都放在临界线上。
    hit_y = [y-v*t for t, y in hits]
    free_y = [y-v*t for t, y in passes]
    top = (max([9.4]+[q for q in free_y if q < 10.6])+min([10.6]+hit_y))/2
    bottom = (min([22.6]+[q for q in free_y if q > 21.4])+max([21.4]+hit_y))/2
    return [x, top, bottom, v, 81., 81., 0.]


def search(trace, state):
    """空区间仅在已定位时表示无解；未定位时不假定任何横坐标。"""
    px, py, vx, vy, _, hit = trace.unbind(-1)
    x = state["x"][:, 0]
    dt = (x[:, None]-px)/torch.where(vx == 0, 1., vx)
    # 沿用第 41 课的去重口径。帧末刚到板面时不能同时算一次穿过和一次反弹。
    crossed = (vx != 0) & (dt > 0) & (dt <= 1) & ((px+vx-x[:, None]).abs() > .0005)
    active = (crossed | hit.bool()) & state["located"][:, None]
    time = dt+torch.arange(trace.size(1), device=trace.device)
    height = py+dt*vy
    rows = [([], []) for _ in range(len(trace))]
    for (i, _), t, y, bounce in zip(active.nonzero().tolist(), time[active].tolist(),
                                    height[active].tolist(), hit[active].tolist(), strict=True):
        rows[i][0 if bounce else 1].append((t, y))

    intervals, examples = [], []
    for center, (hits, passes) in zip(x.tolist(), rows, strict=True):
        spans = _solve(hits, passes) if hits else []
        intervals.append(spans)
        examples.append(_example(center, spans, hits, passes) if spans else [0.]*7)
    example = trace.new_tensor(examples)
    return dict(intervals=intervals, example=example, exists=example[:, 3] != 0)
