"""第52课。在观察到的第16帧分叉，先封存计划，最后才执行真实干扰。"""
import torch

from lesson36_world import limit
from lesson43_plan import cpu_forecast
from lesson51_plan import forecast, hypotheses, polar, sample, utility

POLICIES = ("完整旧计划", "只看到48帧", "预演到80帧", "网络生成", "打乱连接", "保留退路")
TAILS = 32


def templates(pos):
    # 前四项在假想第48帧用届时的位置、速度朝目标发力，负数表示目标飞行时间。
    a, wait = polar(pos, TAILS, 48)
    wait = wait.clone()
    wait[:, :4] = torch.tensor([-6, -10, -18, -26])
    return a, wait


def rollout(pos, vel, goal, packed, actions, waits, prior, gpu):
    """同一候选的所有尾部共享第二推，跨第16、48帧的三帧进球也连续计算。"""
    n, c = waits.shape
    last, at = templates(pos)
    def repeat(z):
        return z[:, None].expand(n, c, *z.shape[1:]).flatten(1, 2)
    a = actions.repeat_interleave(TAILS, 1)
    t = waits.repeat_interleave(TAILS, 1)
    last, at = repeat(last), repeat(at)
    if gpu is None:
        out = cpu_forecast(pos, vel, goal, packed, a, 16, wait=t, continuation=(last, at, prior))
    else:
        header = pos.new_tensor([16, 1]).expand(n, 1, 2)
        extra = torch.cat([header, torch.stack([t, at], -1).float(), last, prior[:, None]], 1)
        out = gpu(pos, vel, goal, extra, a, packed, True, channels=5)
    return out.unflatten(1, (c, TAILS))


def feedback(values, pattern):
    # 只用第二段的4个可见碰撞位做分组。每组只能选同一条末推规则，不能按真实板型挑赢家。
    key = pattern.long() & 15
    assert torch.equal(key, key[:, :, :1].expand_as(key))
    totals = values.new_zeros((*values.shape[:-1], 16))
    totals.scatter_add_(-1, key, values)
    return totals.amax(2).sum(-1)


def terminal(table, state, reached):
    """假想终局能否排除匀速解释、是否连续三帧进球。正式严格裁判只在真实执行后运行。"""
    dist, bits, reject, _, _ = table.unbind(-1)
    m = dist.size(-1)//2
    plausible = (state["prob"][:, 4]/.13).clamp_max(1)[:, None, None, None]
    seen = (bits[..., :m] > 0) | state["located"][:, None, None, None]
    proof = reject[..., :m]*seen
    hits = (dist[..., m:] <= 3.) | reached[:, None, None, None]
    reward = torch.cat([.85*plausible*proof, .15*hits], -1)
    return feedback(reward, bits)/m


def stress(pool):
    a = pool[..., :2]
    perp = torch.stack([-a[..., 1], a[..., 0]], -1)
    angle = torch.deg2rad(a.new_tensor(32.))
    turned = [angle.cos()*a+sign*angle.sin()*perp for sign in (1, -1)]
    actions = torch.stack([a, .40*a, .65*a, 0*a, *turned], 2)
    waits = pool[..., 2:3].long().expand_as(actions[..., 0])
    return actions.flatten(1, 2), waits.flatten(1)


def combine(v):
    normal, low, high, zero, left, right = v.unflatten(1, (-1, 6)).unbind(-1)
    scores = torch.stack([normal, (low+high)/2, zero, (left+right)/2], -1)
    return scores, (scores*scores.new_tensor([.46, .35, .09, .10])).sum(-1)


def predict(scene, trace, pool, gpu, teaching=False):
    pos, vel, goal, state, reached = scene
    packed = hypotheses(state, trace, len(pos), 12 if teaching else 24)
    prior = torch.stack([(trace[:, -1, :2]-goal).square().sum(-1), (pos-goal).square().sum(-1)], 1)
    a, t = stress(pool)
    table = rollout(pos, vel, goal, packed, a, t, prior, gpu)
    scores, total = combine(terminal(table, state, reached))
    if teaching:
        return total
    short = forecast(pos, vel, goal, packed, a, t, 16, gpu)
    early = combine(utility(short, 16, state, reached))[1]
    return dict(scores=scores, total=total, short=early)


def search(x, size):
    """一半独立极坐标采样，一半在原推力附近细搜。"""
    a, t = polar(x, size//2, 16)
    u = sample(size//2, 3, 520)*2-1
    local = limit(x[:, None, :2]+.30*u[:, :2])
    wait = (16*x[:, 2:3]+4*u[:, 2]).round().clamp(0, 16)
    return torch.cat([torch.cat([a, local], 1), torch.cat([t, wait], 1)[..., None]], -1)
