"""第十五课。相同画面下的不同未来，能否用一个可复用的隐状态解释？"""

import json
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from experiment import RUNS, TEST_SIZE, errors, numbers
from lesson3 import generator
from lesson4 import decode
from lesson5 import history, openings
from lesson5_world import ACTIONS
from lesson6 import load_model
from lesson13 import measure, state
import lesson15_world as world
from model import DIM
from physics import CONTEXT, FUTURE, RADIUS, SIZE, render

WEIGHTS = RUNS / "lesson15.pt"
ACTIONS_T = torch.tensor(ACTIONS)
FRAMES = 4


def panel(spins):
    """每颗球复位后在同一组 8 个方向上各试一次，返回无标记视频。"""
    push = ACTIONS_T[49::2]
    actions = push.repeat(len(spins), 1)
    xy = world.fly(torch.full_like(actions, 16), torch.zeros_like(actions), actions,
                   spins.repeat_interleave(len(push)), FRAMES)
    return render(xy).view(len(spins), len(push), FRAMES, SIZE, SIZE), push


@torch.no_grad()
def responses(images):
    # 同一动作的过去与推力完全相同，去掉跨球均值就得到各球特有的特征变化。
    return load_model()[0].encode(images[:, :, :2]).flatten(1)


def discover(z):
    center = z.mean(0)
    _, s, axes = torch.linalg.svd(z - center, full_matrices=False)
    energy = s.square()
    if energy.sum() / len(z) < 1e-7:
        return 0, 0., center, None
    fraction = energy.cumsum(0) / energy.sum()
    rank = int((fraction < .95).sum()) + 1
    return rank, fraction[0].item(), center, axes[0] * (len(z) ** .5 / s[0])


def fit_law(images, push, h):
    """从画面拟合下一步速度。常量、速度的两个分量均可随隐码线性或二次变化。"""
    xy = measure(images)
    origin = torch.full_like(xy[:, :, :1], SIZE / 2)
    delta = torch.cat((origin, xy), 2).diff(dim=2)
    initial = push[None, :, None].expand(len(h), -1, -1, -1)
    v = torch.cat((initial, delta[:, :, :-1]), 2)
    basis = torch.cat((v, torch.ones_like(v[..., :1])), -1)
    factors = torch.stack((torch.ones_like(h), h, h.square()), 1)
    x = (factors[:, None, None, :, None] * basis[..., None, :]).flatten(3)
    # 累加位移以减小球心测量的差分噪声。
    x = x.cumsum(2).flatten(0, 2).double()
    y = (xy - origin).flatten(0, 2).double()
    return torch.linalg.solve(x.T @ x + .001 * torch.eye(9), x.T @ y).float().view(3, 3, 2)


def matrix(law, code):
    return law[0] + code[..., None, None] * (law[1] + code[..., None, None] * law[2])


def simulate(pos, speed, push, coeff, steps=FUTURE):
    v = speed + push
    points = []
    for _ in range(steps):
        v = (v.unsqueeze(-1) * coeff[..., :2, :]).sum(-2) + coeff[..., 2, :]
        pos = pos + v
        wall = pos.clamp(RADIUS, SIZE - RADIUS)
        v = torch.where(pos != wall, -v, v)
        pos = 2 * wall - pos
        points.append(pos)
    return torch.stack(points, -2)


def network():
    return nn.Sequential(nn.Linear(CONTEXT * DIM + 4, 192), nn.SiLU(),
                         nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, FUTURE * DIM))


def predict(net, features, action, h, present):
    x = torch.cat((features.flatten(1), action, (h * present)[:, None], present[:, None]), -1)
    return net(x).reshape(-1, FUTURE, DIM)


def train():
    encoder, first, _ = load_model()
    torch.set_num_threads(2)
    rng = generator(150015)
    hidden = world.spins(192, rng)
    images, push = panel(hidden)
    z = responses(images)
    rank, share, center, axis = discover(z)
    if rank != 1:
        raise ValueError(f"本轮需要 {rank} 个特征方向，不采用单隐码模型")
    h = (z - center) @ axis
    law = fit_law(images, push, h)
    # 训练目标只来自另一开场的未来图像特征。真值仅用于生成视频。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1515)
        net = network()
    with torch.no_grad():
        net[0].weight[:, :-2].copy_(first[0].weight)
        net[0].bias.copy_(first[0].bias)
        net[2:].load_state_dict(first[2:].state_dict())
    steps, batch = 1600, 96
    opt = torch.optim.AdamW(net.parameters(), lr=.0017)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00012)
    losses = []
    for step in range(steps):
        idx = torch.randint(len(h), (batch,), generator=rng)
        pos, speed = openings(batch, rng)
        action = ACTIONS_T[torch.randint(len(ACTIONS), (batch,), generator=rng)]
        present = (torch.rand(batch, generator=rng) > .2).float()
        with torch.no_grad():
            past = encoder.encode(render(history(pos, speed)))
            target = encoder.encode(render(world.fly(pos, speed, action, hidden[idx])))
        pred = predict(net, past, action, h[idx], present)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step in (0, 99, 399, 799, steps - 1):
            losses.append([step + 1, loss.item()])
    # 只用两颗已知标准球给隐码标尺定零点、方向与单位，不参与训练或选动作。
    refs = (responses(panel(torch.tensor([0., 1.]))[0]) - center) @ axis
    torch.save(dict(net=net.state_dict(), law=law, rank=rank, share=share, refs=refs,
                    bounds=torch.stack((h.min(), h.max())), losses=losses), WEIGHTS)
    learned.cache_clear()
    print("rank, share, references", rank, share, refs)
    print("law", law, "losses", losses)


@lru_cache(maxsize=1)
def learned():
    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net = network()
    net.load_state_dict(saved.pop("net"))
    return net.eval().requires_grad_(False), saved


def scale(code, refs):
    return (code - refs[0]) / (refs[1] - refs[0])


def turn(coeff):
    # 仅作解释，提取拟合矩阵最接近的平面旋转角，预测时使用原始系数。
    return torch.rad2deg(torch.atan2(coeff[..., 0, 1] - coeff[..., 1, 0],
                                    coeff[..., 0, 0] + coeff[..., 1, 1]))


@torch.no_grad()
def design(past, net, bounds):
    """只从当前画面出发。比较两端隐码对同一推力预测的第 4 帧特征。"""
    z = load_model()[0].encode(past).repeat_interleave(len(ACTIONS), 0)
    actions = ACTIONS_T.repeat(len(past), 1)
    known = torch.ones(len(z))
    ends = [predict(net, z, actions, h * known, known)[:, FRAMES - 1] for h in bounds]
    gaps = (ends[1] - ends[0]).norm(dim=-1).view(len(past), -1)
    return gaps, gaps.argmax(1)


def infer(past, push, observations, saved):
    """逐帧积累候选隐码的球心误差。每一列只使用截至该帧的画面。"""
    pos, v = state(past)
    grid = torch.linspace(*saved["bounds"], 161)
    coeff = matrix(saved["law"], grid)
    paths = simulate(pos[:, None], v[:, None], push[:, None], coeff, observations.size(1))
    loss = (paths - measure(observations)[:, None]).square().sum(-1).cumsum(-1)
    return grid[loss.argmin(1)]


def probe(past, watch, rng, *, paired=False):
    net, saved = learned()
    gaps, best = design(past, net, saved["bounds"])
    random = torch.randint(1, len(ACTIONS), best.shape, generator=rng)
    if paired:
        random = random[:1].expand_as(best)
    # 与主动组力度相同，方向沿用随机组，隔离力度和选方向的贡献。
    matched = torch.where(best == 0, 0, 1 + (best - 1) // 16 * 16 + (random - 1) % 16)
    trials = {}
    for key, idx in (("active", best), ("passive", torch.zeros_like(best)),
                     ("random", random), ("matched", matched)):
        action = ACTIONS_T[idx]
        seen = watch(action)
        trials[key] = dict(action=idx, code=infer(past, action, seen, saved), observed=seen)
    return trials, gaps


@torch.no_grad()
def forecasts(past, push, code=None):
    net, _ = learned()
    encoder, _, probe_xy = load_model()
    present = torch.full((len(push),), float(code is not None))
    z = encoder.encode(past)
    pred = predict(net, z, push, present if code is None else code, present)
    return pred, decode(pred, probe_xy)


@torch.no_grad()
def exam(seed):
    """对每个新球先探测，再换开场。正式考卷的未来只用于末尾打分。"""
    n = TEST_SIZE
    rng = generator(33000000 + seed)
    hidden = world.spins(n, rng)
    pos = 13 + 6 * torch.rand(n, 2, generator=rng)
    phase = torch.rand(n, 1, generator=rng) * (2 * torch.pi)
    speed = (.18 + .4 * torch.rand(n, 1, generator=rng)) * torch.cat((phase.cos(), phase.sin()), 1)
    past = render(history(pos, speed))
    trials, _ = probe(past, lambda a: render(world.fly(pos, speed, a, hidden, FRAMES)), rng)
    x, v = openings(n, rng)
    push = ACTIONS_T[torch.randint(len(ACTIONS), (n,), generator=rng)]
    images = render(history(x, v))
    codes = {k: r["code"][:, -1] for k, r in trials.items()}
    cases = {"none": None, **codes, "shuffled": codes["active"].roll(1)}
    predicted = {key: forecasts(images, push, code) for key, code in cases.items()}
    _, saved = learned()
    fitted = simulate(*state(images), push, matrix(saved["law"], codes["active"]))
    actual = world.fly(x, v, push, hidden)
    target = load_model()[0].encode(render(actual))
    results = {}
    for k, (z, xy) in predicted.items():
        results[k] = dict(mse=F.mse_loss(z, target).item(),
                          end=errors(xy[:, -1], actual[:, -1]).mean().item())
        if k in trials:
            estimate = scale(trials[k]["code"], saved["refs"])
            results[k].update(mae=numbers((estimate - hidden[:, None]).abs().mean(0)),
                              sign=(estimate[:, -1] * hidden > 0).float().mean().item())
    # 负对照只替换考试时的自旋，画面、推力和已锁定的预测均不变。
    fresh = world.fly(x, v, push, world.spins(n, rng))
    reset = {k: errors(predicted[k][1][:, -1], fresh[:, -1]).mean().item()
             for k in ("none", "active")}
    good = results["active"]["mse"] < .8 * min(results[k]["mse"] for k in ("none", "shuffled"))
    strongest = int((trials["active"]["action"] >= 49).sum())
    return dict(count=n, scores=results, passed=good, reset=reset, strongest=strongest,
                law=errors(fitted[:, -1], actual[:, -1]).mean().item())


@torch.no_grad()
def run_experiment(seed):
    encoder = load_model()[0]
    torch.set_num_threads(2)
    _, saved = learned()
    rng = generator(31000000 + seed)
    hidden = world.twins(rng)
    pos = torch.tensor([[12., 16.]]).repeat(2, 1)
    speed = torch.tensor([[.36, 0.]]).repeat(2, 1)
    push = torch.tensor([[.7, 0.]]).repeat(2, 1)
    past = render(history(pos, speed))
    z = encoder.encode(past)
    prior_z, prior = forecasts(past, push)
    first = world.fly(pos, speed, push, hidden)
    clips = render(first[:, :FRAMES])
    sequential = infer(past, push, clips, saved)
    future = [forecasts(past, push, h)[1] for h in sequential.T]
    pair = dict(past=numbers(history(pos, speed)[0]), push=numbers(push[0]),
                actual=numbers(first), prior=numbers(prior[0]),
                identical=torch.equal(past[0], past[1]) and torch.equal(push[0], push[1]),
                featureGap=(z[0] - z[1]).abs().max().item(),
                forecastGap=(prior_z[0] - prior_z[1]).abs().max().item(),
                separation=errors(first[0, -1], first[1, -1]).item(),
                code=numbers(sequential), estimate=numbers(scale(sequential, saved["refs"])),
                updated=numbers(torch.stack(future)))

    trials, gaps = probe(past, lambda a: render(world.fly(pos, speed, a, hidden, FRAMES)),
                         rng, paired=True)
    active = trials["active"]["code"][:, -1]
    probes = {k: dict(index=int(r["action"][0]), path=numbers(measure(r["observed"])),
                      estimate=numbers(scale(r["code"], saved["refs"])))
              for k, r in trials.items()}

    # 复位同一颗球，保持自旋，改为纵向发球。先预测，再开封真实轨迹。
    x = torch.tensor([[16., 10.]]).repeat(2, 1)
    v = torch.tensor([[0., .54]]).repeat(2, 1)
    impulse = torch.tensor([[0., .7]]).repeat(2, 1)
    images = render(history(x, v))
    paths = {k: forecasts(images, impulse, h)[1] for k, h in
             (("none", None), ("active", active), ("swapped", active.flip(0)))}
    coeff = matrix(saved["law"], active)
    paths["law"] = simulate(*state(images), impulse, coeff)
    answer = world.fly(x, v, impulse, hidden)
    transfer = dict(past=numbers(history(x, v)[0]), actual=numbers(answer),
                    paths={k: numbers(p) for k, p in paths.items()},
                    errors={k: errors(p[:, -1], answer[:, -1]).mean().item() for k, p in paths.items()})
    reference = matrix(saved["law"], saved["refs"])
    return dict(seed=seed, pair=pair, probes=probes, gaps=numbers(gaps[0]), transfer=transfer,
                rank=saved["rank"], share=saved["share"], refs=numbers(saved["refs"]),
                refAngles=numbers(turn(reference)), unit=numbers(reference[1]),
                turns=numbers(turn(coeff)), exam=exam(seed), true=numbers(hidden), factor=world.DEGREES)


if __name__ == "__main__":
    data = run_experiment(73)
    (RUNS / "lesson15.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
