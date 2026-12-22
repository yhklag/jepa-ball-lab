"""第三十二课。由付费校准记录更新快慢变化概率、当前解释和可复用的历史经验。"""
import torch

from lesson28_world import RADIUS
from lesson29_world import OFFSETS
from lesson31_wiring import PAIRS, X
from lesson32_world import STATES, membership


def likelihood(cal, device):
    """给定接线、故障和主门左右偏移，算出三位校准读数的联合似然。"""
    dx = torch.tensor([OFFSETS[0][0], OFFSETS[2][0]], device=device)
    light = torch.special.ndtr((RADIUS - (X - dx).abs())/.36).clamp(1e-7, 1-1e-7)
    fp, fn = cal["flips"]
    p = torch.stack([light, light + fp*(1-light), light*(1-fn)])
    primary = p.repeat(STATES//3, 1)[None, :, :, None].expand(len(PAIRS), -1, -1, 1)
    shared = membership(device).repeat_interleave(3, dim=1)[:, :, None, :]
    aux = torch.where(shared, light[:, None], light.mean())
    rates = torch.cat([primary, aux], -1)
    code = torch.arange(8, device=device)[:, None]
    bits = (code & torch.tensor([4, 2, 1], device=device)).bool()
    return torch.where(bits[None, :, None, None, :], rates[:, None], 1-rates[:, None]).prod(-1)


def infer(bits, cal, method, fixed=.01):
    """0 清空，1 静态，2 固定，3 自适应，4 额外保存曾经有把握的组合。"""
    rates = likelihood(cal, bits.device)
    code = 4*bits[..., 0].long() + 2*bits[..., 1] + bits[..., 2]
    flat = rates.new_full((bits.size(1), STATES), 1/STATES)
    post = flat
    logp = flat.log()
    switch_rate = flat.new_tensor([.01, .20] if method >= 3 else [fixed, fixed])[:, None, None]
    saved = torch.zeros_like(flat)
    history = []
    for t, obs in enumerate(code):
        evidence = rates[t % len(PAIRS), obs]
        like = evidence.mean(-1)
        # 经验库只保留过去的证据。候选编号固定，排序和真值无关。
        archive = saved / saved.sum(1, keepdim=True).clamp_min(1e-12)
        strength = saved.amax(1)
        switch_to = flat + .75*strength[:, None]*(archive-flat)
        hazard = flat.new_zeros(len(flat))
        change = torch.zeros_like(hazard)
        if method < 2 or not t:
            prior = flat if method == 0 else post
            # 对数累积避免静态组因浮点下溢彻底排除旧假设。
            logp = ((flat.log() if method == 0 else logp) + like.log()).log_softmax(1)
            post = logp.exp()
            modes = .5*post.expand(2, -1, -1)
        else:
            # 联合维护变化速度和设备解释。快慢模式每周期有 4% 概率互换。
            mix = .96*modes + .04*modes.flip(0)
            hazard = (mix * switch_rate).sum((0, 2))
            # 转换时排除原组合，剩余权重归一化。对原状态求和，无需看到真实切换。
            leaving = mix * switch_rate / (1-switch_to)
            other = switch_to * (leaving.sum(2, keepdim=True)-leaving).clamp_min(0)
            predicted = mix*(1-switch_rate) + other
            prior = predicted.sum(0)
            norm = (prior*like).sum(1)
            change = (other*like).sum((0, 2))/norm
            modes = predicted*like/norm[:, None]
            post = modes.sum(0)
        # 给当前追球提供联合概率 P(故障,本周期偏移 | 已付费校准)，不硬选接线。
        joint = post[:, :, None] * (.5*evidence/like[..., None])
        sensor = joint.view(len(post), -1, 3, 2).sum(1).flatten(1)
        history.append(dict(prior=prior, post=post, hazard=hazard, change=change,
                            archive=archive, strength=strength, sensor=sensor))
        if method >= 4:
            # 只有有力的证据才写入。每周期衰减 1%，重复确认可以刷新。
            saved = torch.maximum(.99*saved, torch.where(post >= .65, post, 0.))
    return {k: torch.stack([r[k] for r in history]) for k in history[0]}
