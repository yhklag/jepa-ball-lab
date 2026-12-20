"""第十一课。无标签视频流中，预测误差决定何时学习、何时调用已有记忆。"""

from collections import deque
import json
import random
from statistics import mean

import torch
from torch.nn import functional as F

from experiment import RUNS, errors, numbers
from lesson3 import generator
from lesson4 import decode, frozen_encoder
from lesson10 import initial, learner, predict, rollout, worlds
from physics import CONTEXT, render

BATCH, FIT, WINDOW = 16, 64, 5
THRESHOLD = 1.8


def schedule(seed):
    """出题端。每轮都打乱顺序，段长随机，相邻环境不同。"""
    rng = random.Random(5000000 + seed)
    rules, _ = worlds(seed)
    visits = []
    for round_id in range(3):
        order = list(rules)
        rng.shuffle(order)
        while visits and order[0] == visits[-1][0]:
            rng.shuffle(order)
        for name in order:
            duration = rng.randint(80, 104) if round_id == 0 else rng.randint(12, 24)
            visits.append((name, duration))
    return rules, visits


def update(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


class Memory:
    """只接触图像特征。没有物理参数、环境号、轮次、段长和切换通知。"""

    def __init__(self, encoder, reference):
        self.encoder = encoder
        self.nets = [encoder.predictor]
        self.references = [reference]
        self.active = 0
        self.optimizer = None
        self.recent = deque(maxlen=WINDOW)
        self.training_losses = []

    def predict(self, history):
        # 真正用于本批的预测器已经选好，其余模型旁听，事后一起对答案。
        return self.active, [predict(net, history) for net in self.nets]

    def observe(self, guesses, target):
        losses = [F.mse_loss(z, target) for z in guesses]
        scores = [loss.item() for loss in losses]
        if self.optimizer is not None:
            update(self.optimizer, losses[-1])
            self.training_losses.append(scores[-1])
            if len(self.training_losses) == FIT:
                self.nets[-1].eval().requires_grad_(False)
                self.references.append(mean(self.training_losses[-12:]))
                self.optimizer = None
            return scores

        self.active = min(range(len(scores)), key=scores.__getitem__)
        # 先在每批里找最能解释观测的模型，再跨批判断。
        # 同一窗口内出现两个熟悉世界，不要求有一个模型同时解释两者。
        ratio = min(s / ref for s, ref in zip(scores, self.references))
        self.recent.append(ratio)
        if len(self.recent) == WINDOW and sum(r > THRESHOLD for r in self.recent) >= 4:
            net, self.optimizer = learner(self.encoder)
            self.active = len(self.nets)
            self.nets.append(net)
            self.recent.clear()
            self.training_losses.clear()
        return scores


def simulate(encoder, probe, bank, stream):
    """整条流只初始化一次。每次收到一批视频，先锁定两组答案，再揭晓未来。"""
    single, opt = learner(encoder)
    records = []
    for xy in stream:
        history = encoder.encode(render(xy[:, :CONTEXT]))
        chosen, guesses = bank.predict(history)
        alone = predict(single, history)
        fitting = bank.optimizer is not None
        target = encoder.encode(render(xy[:, CONTEXT:]))
        # 单独记录画面里这一条的误差，只供讲解，实际选择使用全批。
        with torch.no_grad():
            example = [F.mse_loss(z[0], target[0]).item() for z in guesses]
        scores = bank.observe(guesses, target)
        update(opt, F.mse_loss(alone, target))

        # 以下坐标、轨迹只用于展示和评估，两路预测都取自本批更新前。
        with torch.no_grad():
            paths = decode(torch.stack([alone, guesses[chosen]]), probe)
            a, b = errors(paths[:, :, -1], xy[:, -1]).mean(1).tolist()
            records.append(dict(chosen=chosen, next=bank.active, fitting=fitting,
                                scores=scores, example=example, single=a, memory=b, xy=numbers(xy[0]),
                                paths=numbers(paths[:, 0])))
    return records


def evaluate(visits, records):
    """事后打开出题记录，给匿名模型标注来源。跨环境学成的模型不算命中。"""
    slots = [dict(world="old", start=0, frozen=0, updates=0)]
    segments = []
    seen = set()
    start = 0
    for world, length in visits:
        rows = records[start:start + length]
        for i, r in enumerate(rows, start + 1):
            if r["fitting"]:
                if r["chosen"] == len(slots):
                    slots.append(dict(world=world, start=i, frozen=None, updates=0))
                slot = slots[r["chosen"]]
                if slot["world"] != world:
                    slot["world"] = "cross"
                slot["updates"] += 1
                if slot["updates"] == FIT:
                    slot["frozen"] = i
            slot = slots[r["chosen"]]
            r["hit"] = (slot["world"] == world and slot["frozen"] is not None
                        and slot["frozen"] <= start)
        hits = [r["hit"] for r in rows]
        segments.append(dict(world=world, start=start, length=length, returning=world in seen,
                             hits=sum(hits), delay=hits.index(True) if any(hits) else None,
                             updates=sum(r["fitting"] for r in rows),
                             single=mean(r["single"] for r in rows),
                             memory=mean(r["memory"] for r in rows)))
        start += length
        seen.add(world)
    return slots, segments


def run_experiment(seed):
    torch.set_num_threads(2)
    encoder, probe = frozen_encoder()
    rules, visits = schedule(seed)
    # 第一课模型在独立的旧视频上标定常态特征误差。
    old, _ = rollout(*initial(512, generator(6000000 + seed)))
    z = encoder.encode(render(old))
    reference = F.mse_loss(encoder.forecast(z[:, :CONTEXT]), z[:, CONTEXT:]).item()
    bank = Memory(encoder, reference)
    rng = generator(7000000 + seed)
    stream = (rollout(*initial(BATCH, rng), **rules[name])[0]
              for name, duration in visits for _ in range(duration))
    records = simulate(encoder, probe, bank, stream)
    slots, segments = evaluate(visits, records)
    return dict(seed=seed, batch=BATCH, fit=FIT, threshold=THRESHOLD, window=WINDOW,
                rules=rules, records=records, slots=slots, visits=segments,
                references=bank.references)


if __name__ == "__main__":
    data = run_experiment(73)
    (RUNS / "lesson11.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
