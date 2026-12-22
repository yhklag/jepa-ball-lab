"""第二十八课出题。孪生球场连同墙壁平移，局部物理相同，外部光门不平移。"""
import torch

from lesson3 import generator
from lesson16_world import unit
from lesson21_world import pushes
from lesson23_world import ACTIONS, openings
from lesson25 import Branches, inputs
from lesson25_world import simulate

FRAMES = (35, 37, 39, 41, 43)
SITES = tuple((x, y) for y in (6, 16, 26) for x in (6, 16, 26))
RADIUS = 2.5
DESIGNS = torch.cartesian_prod(torch.arange(8), torch.arange(len(FRAMES)), torch.arange(len(SITES)))
NOVEL = DESIGNS.sum(1) % 2 == 1


@torch.no_grad()
def scenes(base, n, seed, device):
    """一行是一对双胞胎。所有试推都从同一段热身重新开始，作用延迟为三帧。"""
    enc, net, model = base
    rng = generator(seed + 28000000)
    film, speed, _, _ = openings(n, seed)
    film, speed = film.to(device), speed.to(device)
    bank = Branches(model, *inputs(enc, net, film))
    # 0 号是中等力度的开场观测，随后八个方向用同样的强推。
    first = torch.randint(8, (n, 1), generator=rng) * 3 + 1
    actions = torch.cat([first, (torch.arange(8) * 3 + 2).expand(n, -1)], 1).to(device)
    row = torch.arange(n, device=device)
    forecast = bank.paths[row[:, None], 3, actions]
    force = pushes(*ACTIONS.T).to(device)[actions]
    local = simulate(film[:, -1, None], speed[:, None], force, torch.full_like(actions, 3))
    shift = unit(torch.rand(n, generator=rng) * 2 * torch.pi)
    shift = (shift * (1.3 + 1.2 * torch.rand(n, 1, generator=rng))).to(device)
    noise = torch.randn(n, 5, 12, 2, generator=rng).to(device)
    # 甲的外部真位置为 X，乙为 X+δ。两边对外的 M 都为 q+δ，A 和共用零点的 B 都为 X 加噪声。
    m = forecast + shift[:, None, None]
    a, b = local[:, 0] + .16 * noise[:, 0], local[:, 0] + .16 * noise[:, 1]
    motion = local[:, 0] - local[:, 0, :1] + .09 * noise[:, 2]
    reverse = (first[:, 0].to(device) // 3 + 4) % 8 + 1
    retry = torch.stack([m[row, reverse], local[row, reverse] + .16 * noise[:, 3]], 1)
    marker = .16 * noise[:, 4, :8].mean(1)
    # 对照设备 B 使用独立零点，或把标记钉在外部支架上。标记读数先减已知坐标。
    external_b = torch.stack([b, b + shift[:, None]], 1)
    external_mark = torch.stack([marker, marker - shift], 1)
    d, t, r = DESIGNS.to(device).T
    points = local[:, 1:][:, d, local.new_tensor(FRAMES, dtype=torch.long)[t] - 32]
    physical = torch.stack([points, points + shift[:, None]], 1)
    distance = (physical - local.new_tensor(SITES)[r]).norm(dim=-1)
    # 径向读数有独立噪声。配对双方及所有策略共用同一批噪声。
    jitter = .36 * torch.randn(n, 1, len(DESIGNS), generator=rng).to(device)
    hit = distance + jitter <= RADIUS
    visible = dict(m=m[:, 0], a=a, b=b, predicted=m[:, 1:], motion=motion, retry=retry)
    # 留给下一课出题端模拟光门延迟。最早的第 35 帧需要回读第 33 帧。
    earlier = local[:, 1:][:, d, local.new_tensor(FRAMES, dtype=torch.long)[t] - 34]
    exam = dict(external_b=external_b, external_mark=external_mark, hit=hit, physical=physical,
                earlier=torch.stack([earlier, earlier + shift[:, None]], 1), jitter=jitter)
    return visible, exam
