"""第51课。只从已观测的前缀生成推力。假想扰动与场地的实际随机数完全分开。"""
import math

import torch

from lesson36 import centers
from lesson36_world import limit
from lesson41_plan import edges
from lesson41_sense import draw, library
from lesson43_plan import cpu_forecast, history_events

POLICIES = ("第50课基线", "两人择优", "放开第二推", "第二推预演故障", "再加首推预防",
            "预防后只选两人", "按需第三路")
NAMES = ("旧控制器", "新控制器", "自主生成")


def forecast(pos, vel, goal, packed, actions, wait, start, gpu):
    """每个二维冲量自带整数等待帧。首推的特别情景是滑行至48帧，期间无第二次加速。"""
    if gpu is None:
        return cpu_forecast(pos, vel, goal, packed, actions, start, wait=wait)
    header = pos.new_tensor([start, 1]).expand(len(pos), 1, 2)
    times = torch.stack([wait, wait*0], -1).float()
    return gpu(pos, vel, goal, torch.cat([header, times], 1), actions, packed, True, channels=6)


def sample(n, size, seed):
    return torch.quasirandom.SobolEngine(size, scramble=True, seed=seed).draw(n)


def hypotheses(state, trace, n, half):
    """一半条件停顿样本用于核验，一半混合样本估计进球。绝不读取出题墙。"""
    u = sample(2*half, 3, 511)
    if state is None:
        pause = library()[4, (u[:half, 0]*768).long()]
        mixed = library().flatten(0, 1)[(u[half:, 0]*3840).long()]
        walls = torch.cat([pause, mixed], 0).expand(n, -1, -1).clone()
        walls[..., 0] = 14+2*(3*u[:, 1]).floor()+.4*u[:, 2]-.2
        return torch.cat([walls, walls.new_zeros(n, 2*half, 17)], -1)
    kinds = torch.arange(5).expand_as(state["prob"])
    pause, _ = draw(state, kinds == 4, half)
    mix, _ = draw(state, kinds >= 0, half)
    walls = torch.cat([pause, mix], 1)
    walls[..., 0] += (~state["located"])[:, None]*(.4*u[:, 2]-.2)
    return history_events(trace, walls)


def utility(table, start, state, reached):
    distance, flags, reject, narrow, count, speed = table.unbind(-1)
    m = distance.size(-1)//2
    bits = flags[..., :m].long()
    hit = (distance[..., m:] <= 2.95).float().mean(-1)
    seen = bits > 0
    if state is not None:
        seen = seen | state["located"][:, None, None]
    proof = (reject[..., :m]*seen).mean(-1)
    room = narrow[..., :m].mean(-1)
    if start == 0:
        early = ((bits & 3) != 0).float().mean(-1)
        late = ((bits & 60) != 0).float().mean(-1)
        return proof+.36*room+.21*early+.07*late+.06*hit+.07*seen.float().mean(-1)
    # 在停顿已经很不可能的现场，把推力让给得分。概率只来自相机反演。
    plausible = (state["prob"][:, 4:5]/.13).clamp_max(1.)
    need = (~reached)[:, None]
    if start == 16:
        twice = (count[..., :m] >= 2).float().mean(-1)
        spread = (((bits & 3) != 0) & ((bits & 12) != 0)).float().mean(-1)
        # 第48帧还需反复到达挡板。水平速度大，余下32帧能创造更多相遇。
        reserve = (speed[..., :m]/2.4).clamp_max(1).mean(-1)
        evidence = proof+.29*room+.15*seen.float().mean(-1)+.09*twice+.05*spread+.07*reserve
        return plausible*evidence+.18*hit*need
    # 与混合世界对照。停顿特有的碰撞模式更支持最终辨认。
    votes = flags.new_zeros((*flags.shape[:-1], 16))
    side = votes.scatter_add(-1, bits, torch.ones_like(bits, dtype=flags.dtype))
    all_votes = votes.scatter_add(-1, flags.long(), torch.ones_like(flags))
    purity = (side/all_votes.clamp_min(1)).gather(-1, bits)
    evidence = (.68+.32*purity)*reject[..., :m]*seen
    return plausible*(evidence.mean(-1)+.035*room)+.20*hit*need


def stress(actions, fine):
    # 规划使用固定的压力测试，实际故障的类型、方向和比例都还未知。
    levels = [.40, .525, .65] if fine else [.525]
    angles = [-40., -24., 24., 40.] if fine else [-32., 32.]
    tests = [actions]+[actions*r for r in levels]+[actions*0]
    perp = torch.stack([-actions[..., 1], actions[..., 0]], -1)
    for a in angles:
        tests.append(math.cos(math.radians(a))*actions+math.sin(math.radians(a))*perp)
    return torch.cat(tests, 1), len(levels)


def combine(values, robust):
    normal, reduced, failed, turned = values.unbind(-1)
    if not robust:
        return normal
    return .46*normal+.35*reduced+.09*failed+.10*turned


def gather(t, ix):
    return t[torch.arange(len(ix))[:, None], ix]


def score(scene, packed, actions, wait, start, gpu, robust=False, fine=False):
    pos, vel, goal, state, reached = scene
    if not robust:
        out = forecast(pos, vel, goal, packed, actions, wait, start, gpu)
        return utility(out, start, state, reached)
    a, k = stress(actions, fine)
    times = wait.repeat(1, a.size(1)//actions.size(1))
    out = forecast(pos, vel, goal, packed, a, times, start, gpu)
    v = utility(out, start, state, reached).unflatten(1, (-1, actions.size(1)))
    return torch.stack([v[:, 0], v[:, 1:k+1].mean(1), v[:, k+1], v[:, k+2:].mean(1)], -1)


def refine(scene, packed, actions, wait, start, gpu, robust=False):
    """先覆盖整圆，再围绕优胜者同时改方向、长度与时刻。保留本身以防细搜变差。"""
    n = len(actions)
    delta = 2*sample(16, 3, 517)-1
    delta[0] = 0
    for radius, dt in ((.21, 3), (.044, 1), (.009, 0)):
        v = score(scene, packed, actions, wait, start, gpu, robust)
        key = combine(v, True) if robust else v
        ix = key.topk(10, 1).indices
        seed, at = gather(actions, ix), gather(wait, ix)
        actions = limit((seed[:, :, None]+radius*delta[:, :2]).reshape(n, -1, 2))
        move = (delta[:, 2]*dt).round().long() if start else torch.zeros(16, dtype=torch.long)
        wait = (at[:, :, None]+move).clamp(0, 16).flatten(1)
    v = score(scene, packed, actions, wait, start, gpu, robust)
    ix = (combine(v, True) if robust else v).topk(24 if start == 48 else 6, 1).indices
    return gather(actions, ix), gather(wait, ix)


def opening(pos, vel, goal, original, gpu, margin):
    """假定下一推可能完全失效，首推候选在尚未观测板位时共同预演到第48帧。"""
    n = len(pos)
    scene = pos, vel, goal, None, None
    packed = hypotheses(None, None, n, 72)
    u = sample(768, 2, 512)
    direction = (16-pos[:, 0:1]).sign()
    vx = direction*(.45+1.65*u[:, 0])
    vy = (u[:, 1]-.5)*2.4
    free = limit(torch.stack([vx, vy.expand_as(vx)], -1)-vel[:, None])
    a = torch.cat([original[:, None], free], 1)
    delays = torch.zeros(a.shape[:2], dtype=torch.long)
    extra, _ = refine(scene, packed[:, ::3], a, delays, 0, gpu)
    pool = torch.cat([original[:, None], extra], 1)
    values = score(scene, packed, pool, delays[:, :pool.size(1)], 0, gpu)
    best, ix = values.max(1)
    use = best > values[:, 0]+margin
    chosen = pool[torch.arange(n), torch.where(use, ix, 0)]
    return chosen, torch.stack([values[:, 0], best], 1), use


def polar(pos, count, start):
    u = sample(count, 3, 510+start)
    angle = 2*math.pi*u[:, 0]
    radius = (u[:, 1]*1.31).clamp_max(1).sqrt()*1.4
    a = torch.stack([angle.cos(), angle.sin()], -1)*radius[:, None]
    wait = (u[:, 2]*17).long()
    return a.expand(len(pos), -1, -1), wait.expand(len(pos), -1)


def middle(scene, trace, pair, when, gpu, threshold):
    n = len(pair)
    packed = hypotheses(scene[3], trace, n, 72)
    # 先判两位控制器。失效分对同一首推下的动作相同，不用它给控制器排序。
    two = score(scene, packed, pair, when, 16, gpu, True, True)
    confidence = .50*two[..., 0]+.35*two[..., 1]+.15*two[..., 3]
    weak = confidence.amax(1) < threshold
    # 按需组仅请求 weak 行。其余行也为「无条件搜索」对照组计算，七组共享同一批推演。
    a, t = polar(scene[0], 512, 16)
    tips = edges(scene[0], scene[1], packed[..., :7], 16)
    a = torch.cat([a, tips, limit(tips/.525)], 1)
    t = torch.cat([t, torch.zeros(n, 2*tips.size(1), dtype=torch.long)], 1)
    a, t = torch.cat([pair, a], 1), torch.cat([when, t], 1)
    nominal = refine(scene, packed[:, ::3], a, t, 16, gpu)
    robust = refine(scene, packed[:, ::4], a, t, 16, gpu, True)
    pool = torch.cat([pair, nominal[0], robust[0]], 1)
    wait = torch.cat([when, nominal[1], robust[1]], 1)
    extra = score(scene, packed, pool[:, 2:], wait[:, 2:], 16, gpu, True, True)
    values = torch.cat([two, extra], 1)
    normal, safety = combine(values, False), combine(values, True)
    # 一个提议可能仅仅复制了某位控制器的动作，不把它记成创造。
    same = ((pool[:, 2:, None]-pair[:, None]).norm(dim=-1)<1e-4) & (wait[:, 2:, None]==when[:, None])
    novel = ~same.any(-1)
    results = []
    for key, allowed in ((normal, False), (normal, True), (safety, True),
                         (safety, False), (safety, weak)):
        # 正常组只接触按正常执行生成的六个新候选。
        count = 6 if key is normal else 12
        new = key[:, 2:2+count].masked_fill(~novel[:, :count], -torch.inf).argmax(1)+2
        ix = torch.stack([torch.zeros_like(new), torch.ones_like(new), new], 1)
        available = novel[:, :count].any(1) & allowed
        ranks = gather(key, ix)
        ranks[~available, 2] = -torch.inf
        choice = ranks.argmax(1)
        x = torch.arange(n), ix[torch.arange(n), choice]
        results.append(dict(action=pool[x], wait=wait[x], weak=weak, generated=available, choice=choice,
                            actions=gather(pool, ix), waits=gather(wait, ix), values=gather(values, ix),
                            scores=gather(key, ix)))
    return results


def last(scene, trace, gpu):
    pos, vel, goal, state, reached = scene
    n = len(pos)
    packed = hypotheses(state, trace, n, 72)
    a, t = polar(pos, 2048, 48)
    # 瞄准假想端点和外墙镜像，避免在极窄的擦边解附近只有一次随机采样。
    tips = edges(pos, vel, packed[..., :7], 48)
    times = torch.arange(0, 17, 2).repeat_interleave(tips.size(1))
    a = torch.cat([a, tips.repeat(1, 9, 1)], 1)
    t = torch.cat([t, times.expand(n, -1)], 1)
    # 给进球保留直达和一跳反射种子，即使粗搜恰好没有低速命中。
    points = torch.stack([goal, torch.stack([goal[:, 0], 3.2-goal[:, 1]], 1),
                          torch.stack([goal[:, 0], 60.8-goal[:, 1]], 1)], 1)
    aim = limit((points-pos[:, None])[:, :, None]/torch.arange(4, 32)[None, :, None]-vel[:, None, None])
    a = torch.cat([a, aim.flatten(1, 2)], 1)
    t = torch.cat([t, torch.zeros(n, 84, dtype=torch.long)], 1)
    pool, wait = refine(scene, packed[:, ::4], a, t, 48, gpu)
    values = score(scene, packed, pool, wait, 48, gpu)
    idx = torch.arange(n), values.argmax(1)
    return pool[idx], wait[idx], values[idx]
