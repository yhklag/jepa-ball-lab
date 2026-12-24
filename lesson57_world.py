"""第57课。分层判断和反事实验证只能使用已观察的开场。"""
import torch

import lesson56_eval as last
from lesson56_world import env, matched

TEST = (57101, 57102, 57103)
CHECK = (57201, 57202, 57203)


def probes(visible, test):
    """以可见位置及目标固定抽签，同样的画面共享预演，正式扰动使用另一随机源。"""
    key = (visible[:, 0, [3, 4, 7, 8]]*3200).round().long()
    seeds = key @ torch.tensor([1, 3201, 3201**2, 3201**3])
    draws = torch.stack([torch.rand(2, generator=torch.Generator().manual_seed(s+57000000))
                         for s in seeds.tolist()])
    # 在限幅区间上下半段各取一次，避开真实执行参数。
    ratios = .35+.175*(draws+torch.arange(2))
    amp, angle = test.unbind(1)
    delta = test.new_tensor([-1., 1.])
    nearby = torch.stack([amp[:, None]+.05*delta*(amp != 1)[:, None],
                          angle[:, None]+5*delta*(angle != 0)[:, None]], 2)
    return nearby, ratios


def prepare(refs, op, wall, visible, gpu):
    evidence = last.prepared(refs, op, wall, visible, gpu)
    near, ratios = probes(visible["x"], evidence["test"])
    opened = env.lab.opening(op, wall)

    def run(tests):
        return torch.stack([matched(opened, visible["pool"], settings, gpu)
                            for settings in tests.unbind(1)], 2)

    return dict(**evidence, near=run(near), localFaults=near, ratios=ratios,
                caps=run(torch.stack([ratios, torch.zeros_like(ratios)], 2)))
