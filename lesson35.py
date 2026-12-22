"""第三十五课。给出同一局的付费观测和球路，结算之后才允许用甲乙反馈。"""
import json

import torch

from experiment import RUNS
from lesson27 import instruments
from lesson28_world import DESIGNS, FRAMES, SITES
from lesson31_wiring import PAIRS
from lesson34_world import describe, prepare
from lesson35_audit import audit
from lesson35_memory import METHODS, run_methods

REPORT = RUNS / "lesson35.json"


def example(i, data, tape, log, masks):
    # 原两组从上课的公开事件重建卡片状态，不以本课的拆分规则改写旧策略。
    old = [[None]*8 for _ in range(2)]
    cases = []
    for t, bits in enumerate(data["bits"][:, i]):
        fields = {k: log[k][t, i].tolist() for k in
                  ("estimate", "offer", "used", "slot", "action", "span", "source", "trialAge",
                   "margin", "loss", "answer", "fallbackLoss", "fallback")}
        actual = {k: tape[k][t, i].tolist() for k in
                  ("kind", "env", "age", "dx", "direction", "returning", "truth")}
        for g, bank in enumerate(old):
            for card in bank:
                if card:
                    card[1] *= .995
            used = fields["used"][g]
            if used:
                bank[used-1][1] += fields["fallbackLoss"]-fields["loss"][g]
                bank[used-1][2] += 1
            action = fields["action"][g]
            if action in (1, 2, 3):
                j = fields["slot"][g]-1
                bank[j] = [t+1, .5*bank[j][1], bank[j][2]] if action == 3 else [t+1, 0., 0]
        cards = []
        for g, bank in enumerate(old + log["cards"][t, i].tolist()):
            row = []
            for j, card in enumerate(bank):
                origin = int(masks[t, i, g, j])
                assert bool(origin) == bool(card and card[0])
                row.append([int(card[0]), card[1], int(card[2]), origin] if origin else None)
            cards.append(row)
        steps = []
        pre = [.5]*len(METHODS)
        for k, index in enumerate(data["design"][t, i]):
            d, frame, site = DESIGNS[index].tolist()
            post = log["post"][t, i, :, k].tolist()
            steps.append(dict(frame=FRAMES[frame], center=SITES[site], pre=pre, post=post,
                              paths=data["paths"][t, i, :, d].tolist(), hit=bool(data["hit"][t, i, k])))
            pre = post
        cases.append(dict(fields, **actual, gates=PAIRS[t%3], bits=bits.int().tolist(), steps=steps,
                          cards=cards, actual=describe(tape, t, i), changed=t > 0 and actual["age"] == 0))
    return dict(cases=cases)


@torch.no_grad()
def replay(seed, report):
    torch.set_num_threads(2)
    data, tape = prepare(instruments("cpu"), 2, seed, "cpu", report["cal"])
    log = run_methods(data, report["cal"], lambda t: tape["truth"][t], trace=True)
    _, masks = audit(tape["env"], log, trace=True)
    return dict(report, seed=seed, examples=[example(i, data, tape, log, masks) for i in (0, 1)])


def run_experiment(seed):
    return replay(seed, json.loads(REPORT.read_text("utf8")))
