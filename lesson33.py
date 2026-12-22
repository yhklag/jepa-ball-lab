"""第三十三课。冻结 JEPA 球路，比较设备世界模型，五组只接触相同的六位付费观测。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28_world import DESIGNS, FRAMES, SITES
from lesson31_wiring import PAIRS
from lesson33_memory import observe, trust
from lesson33_world import describe, prepare

REPORT = RUNS / "lesson33.json"
METHODS = ("无经验库", "旧库复用", "信任门控", "临时新模型", "保留新模型")


def run_methods(data, cal):
    bit = data["hit"][..., None, None, :]
    table = data["table"]
    # 同一周期的三个追球读数共享球场与仪器状态，先逐项累乘、再边缘化。
    evidence = torch.where(bit, table, 1-table).cumprod(-1)
    response = evidence[..., -1].mean(2)
    gate = trust(data["bits"], cal)
    log = observe(data["bits"], response, gate)
    old = torch.stack([gate["cold"]["sensor"], gate["warm"]["sensor"], gate["sensor"]], 2)
    weights = torch.cat([torch.nn.functional.pad(old, (0, table.size(-2)-6)),
                         log["sensor"].unsqueeze(2), log["chosen"].unsqueeze(2)], 2)
    lamp = torch.stack([gate["a"], gate["b"], gate["prob"], log["active"], log["prob"]], 2)
    joint = (evidence[:, :, None]*weights[..., None, :, None]).sum(-2)*.5
    likelihood = joint.sum(-2)
    post = joint[..., 1, :]/likelihood
    p = post[..., -1]
    answer = torch.where(p >= .88, 1, torch.where(p <= .12, 0, -1))
    return dict(prob=lamp, post=post, answer=answer, chase=likelihood[..., -1],
                weight=gate["weight"], **{k: log[k] for k in
                ("alarm", "score", "surprise", "created", "used")})


def example(i, data, tape, log):
    cases, origins = [], {}
    for t, bits in enumerate(data["bits"][:, i]):
        fields = {k: log[k][t, i].tolist() for k in
                  ("weight", "prob", "answer", "created", "used", "score", "alarm")}
        steps = []
        pre = [.5]*len(METHODS)
        for j, index in enumerate(data["design"][t, i]):
            d, frame, site = DESIGNS[index].tolist()
            post = log["post"][t, i, :, j].tolist()
            steps.append(dict(frame=FRAMES[frame], center=SITES[site], pre=pre, post=post,
                              paths=data["paths"][t, i, :, d].tolist(), hit=bool(data["hit"][t, i, j])))
            pre = post
        actual = describe(tape, t, i)
        if fields["created"]:
            origins[fields["created"]] = f"第 {t+1} 周期 · {actual}"
        age = int(tape["age"][t, i])
        cases.append(dict(fields, gates=PAIRS[t%3], bits=bits.int().tolist(), steps=steps,
                          dx=float(tape["dx"][t, i]), actual=actual, kind=int(tape["kind"][t, i]),
                          returning=bool(tape["returning"][t, i]), truth=int(tape["truth"][t, i]),
                          age=age, changed=t > 0 and age == 0, origin=origins.get(fields["used"], "")))
    return dict(cases=cases)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    cal = report["cal"]
    data, tape = prepare(instruments("cpu"), 4, seed, "cpu", cal)
    log = run_methods(data, cal)
    return dict(report, seed=seed, examples=[example(i, data, tape, log) for i in (0, 1)])


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
