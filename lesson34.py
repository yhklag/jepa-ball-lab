"""第三十四课。回放先给出读前卡号、门位预测和逐次追球概率，结算时再展示卡位变动。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28_world import DESIGNS, FRAMES, SITES
from lesson31_wiring import PAIRS
from lesson34_memory import METHODS, run_methods
from lesson34_world import describe, prepare

REPORT = RUNS / "lesson34.json"


def example(i, data, tape, log):
    cases = []
    for t, bits in enumerate(data["bits"][:, i]):
        fields = {k: log[k][t, i].tolist() for k in
                  ("estimate", "velocity", "alarm", "oldAlarm", "cut", "offer", "oldOffer",
                   "used", "slot", "action", "span", "loss", "fallbackLoss", "answer")}
        actual = {k: tape[k][t, i].tolist() for k in
                  ("kind", "env", "age", "dx", "direction", "returning", "truth")}
        steps = []
        pre = [.5]*len(METHODS)
        for j, index in enumerate(data["design"][t, i]):
            d, frame, site = DESIGNS[index].tolist()
            post = log["post"][t, i, :, j].tolist()
            steps.append(dict(frame=FRAMES[frame], center=SITES[site], pre=pre, post=post,
                              paths=data["paths"][t, i, :, d].tolist(), hit=bool(data["hit"][t, i, j])))
            pre = post
        cases.append(dict(fields, **actual, gates=PAIRS[t%3], bits=bits.int().tolist(), steps=steps,
                          actual=describe(tape, t, i), changed=t > 0 and actual["age"] == 0))
    return dict(cases=cases)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    data, tape = prepare(instruments("cpu"), 2, seed, "cpu", report["cal"])
    log = run_methods(data, report["cal"])
    return dict(report, seed=seed, examples=[example(i, data, tape, log) for i in (0, 1)])


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
