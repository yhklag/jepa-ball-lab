"""第四十三课。联合约束板位、初始上下沿和匀速，只有连续外包区间为空才排除匀速。"""
import torch

from lesson42_search import _clip, _solve

TOL = 1e-5  # 反射位置和图像拟合的数值余量，单位为格。
COUNT = 16


def _align(trace):
    # 视觉层在残差超过 .001 时确认反弹。若上一帧刚擦过板面，这一帧才会看见反向运动。
    # 只在上一帧有未解释的小残差、本帧又恰好缺少两倍原速度时，把反弹还原到上一帧。
    for prev, curr in zip(trace, trace[1:]):
        if not curr[5] or prev[5]:
            continue
        gap = prev[0]+prev[2]-prev[4]
        if (TOL < abs(gap) <= .001+TOL and prev[2] and 0 < gap/prev[2] <= 2
                and abs(curr[0]+curr[2]-curr[4]-2*prev[2]) <= TOL):
            prev[5], curr[5] = 1., 0.
            curr[2] -= 2*prev[2]


def _events(trace, x, radius):
    hits, passes = [], []
    for i, (px, py, vx, vy, _, reflected) in enumerate(trace):
        if not vx:
            continue
        dt = (x-px)/vx
        # 未反弹只有在整段横坐标都经过时才能用作穿越证据。帧末贴板沿用上课去重。
        if not reflected and not (0 < dt <= 1 and abs(px-x) > radius
                                  and abs(px+vx-x) > radius+.0005):
            continue
        error = TOL+(abs(vy)+.095)*(radius+TOL)/abs(vx)
        (hits if reflected else passes).append((i+dt, py+dt*vy, error))
    return hits, passes


def _outer(hits, passes):
    """q=y-vt。横坐标变化引起的 |Δq| 用逐事件的 error 包住，可多留解，不靠采样判空。"""
    lo, hi = -.095, .095
    for t, y, error in hits:
        lo, hi = _clip(lo, hi, y-error-22.6, t)
        lo, hi = _clip(lo, hi, 9.4-y-error, -t)
    spans = [[a, b] for a, b in ((lo, min(hi, -.062)), (max(lo, .062), hi)) if a <= b]
    for t, y, error in passes:
        kept = []
        for sign, edge in ((1, 10.6), (-1, 21.4)):
            lower, upper = -.095, .095
            for t0, y0, err0 in [(0., edge, 0.), *hits]:
                lower, upper = _clip(lower, upper, sign*(y-y0)-error-err0, sign*(t-t0))
            for a, b in spans:
                left, right = max(a, lower), min(b, upper)
                if left <= right:
                    kept.append([left, right])
        spans = kept
    return sorted(spans)


def _walls(profiles):
    """同一速度可对应多种板长。交替尝试内点与靠近四角的几何，覆盖每个速度分支。"""
    rivals = []
    for i in range(COUNT):
        x, lo, hi, hits, passes = profiles[i % len(profiles)]
        j = i//len(profiles)
        f = (.5, .03, .97, .25, .75)[j % 5]
        v = lo+f*(hi-lo)
        q = [y-v*t for t, y in hits]
        free = [y-v*t for t, y in passes]
        a0, a1 = max([9.4]+[z for z in free if z < 10.6]), min([10.6]+q)
        b0, b1 = max([21.4]+q), min([22.6]+[z for z in free if z > 21.4])
        fa, fb = (.5, .5) if j == 0 else (.97 if j & 1 else .03, .97 if j & 2 else .03)
        rivals.append([x, a0+fa*(a1-a0), b0+fb*(b1-b0), v, 81., 81., 0.])
    return rivals


def search(trace, state):
    """只收图像测量。未定位时给规划器提供试探样本；此时不能用样本缺席宣布无解。"""
    intervals, ranges, rivals, uncertain = [], [], [], []
    for row, located in zip(trace.tolist(), state["located"].tolist(), strict=True):
        _align(row)
        xs = [(px+vx+end)/2 for px, _, vx, _, end, bounced in row if bounced]
        valid = located and bool(xs) and max(xs)-min(xs) <= 2*TOL
        if valid:
            left, right = max(xs)-TOL, min(xs)+TOL
            center = min(max(sum(xs)/len(xs), left), right)
            radius = max(right-center, center-left)
            spans = _outer(*_events(row, center, radius))
            candidates = [center, left, right] if spans else []
        else:
            # 没有反弹，或各次定位相互矛盾。三个初始位置带内抽样只用于提出实验。
            left, right = 13.8, 18.2
            spans = []
            candidates = [] if xs else [x+dx for dx in (0., -.17, .17) for x in (14., 16., 18.)]
        profiles = []
        for x in candidates:
            hits, passes = [[e[:2] for e in events] for events in _events(row, x, 0.)]
            for lo, hi in _solve(hits, passes):
                profiles.append((x, lo, hi, hits, passes))
            if valid and profiles:
                break
        profiles.sort(key=lambda p: p[1]-p[2])
        # 边界不确定时保留未知，不能把外包放宽得到的点冒充已验证的具体反例。
        uncertain.append(bool((spans or not valid) and not profiles))
        ranges.append([left, right])
        intervals.append(spans)
        rivals.append(_walls(profiles) if profiles else [[0.]*7]*COUNT)
    walls = trace.new_tensor(rivals)
    unknown = state["located"].new_tensor(uncertain)
    return dict(intervals=intervals, xrange=trace.new_tensor(ranges), rivals=walls, example=walls[:, 0],
                exists=(walls[:, 0, 3] != 0) | unknown, uncertain=unknown)
