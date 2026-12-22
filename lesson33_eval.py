"""第三十三课。按装置配对统计。环境编号、首次出现和重逢标记只用于评分。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson28 import PRICE
from lesson31_eval import mean, paired
from lesson32 import REPORT as LAST
from lesson32_eval import matched_errors
from lesson33 import METHODS, REPORT, replay, run_methods
from lesson33_history import summarize
from lesson33_memory import CAPACITY, WINDOW
from lesson33_world import KINDS, ROUNDS, prepare

SEEDS = (330102, 331102, 332102)
BENCHES = 64


def detection(d):
    kind, alarm = d["kind"], d["alarm"]
    novel = kind > 0
    # 把同样多的警报名额事后给最出乎意料的单局；该排序不能作为在线策略。
    order = d["surprise"].flatten().argsort(descending=True, stable=True)
    single = torch.zeros_like(alarm).flatten()
    single[order[:int(alarm.sum())]] = True
    single = single.view_as(alarm)
    return dict(recall=mean(alarm[novel]), falseRate=mean(alarm[~novel]),
                byType=[mean(alarm[kind == i]) for i in range(1, 4)],
                tableN=int((~novel).sum()), novelN=int(novel.sum()),
                tp=int(alarm[novel].sum()), fp=int(alarm[~novel].sum()),
                first=mean(alarm[novel & ~d["returning"]]),
                again=mean(alarm[novel & d["returning"]]),
                settledFalse=mean(alarm[~novel & (d["age"] >= 9)]),
                singleRecall=mean(single[novel]), singleFalse=mean(single[~novel]))


def recall(d, early, loss):
    # 对每个重逢片段独立核验卡片来源。整窗都来自初遇、且重逢前三轮没在用，才叫找回。
    i, t = (early & (d["age"] == 0)).nonzero(as_tuple=True)
    created, used = d["created"], d["used"]
    row, time = (created > 0).nonzero(as_tuple=True)
    birth = torch.full((len(created), CAPACITY+1), -1, dtype=torch.long)
    birth[row, created[row, time]] = time
    window = t[:, None]+torch.arange(4)
    calls = used[i[:, None], window]
    before = used[i[:, None], t[:, None]-torch.arange(1, 4)]
    clean = d["age"] >= WINDOW-1
    original = clean & ~d["returning"]
    same = d["env"][i] == d["env"][i, t, None]
    eligible = (original[i] & same & (created[i] > 0)).any(1)
    b = birth[i[:, None], calls]
    real = calls > 0
    nonsticky = (calls[..., None] != before[:, None, :]).all(-1)
    correct = real & original[i[:, None], b] & same.gather(1, b.clamp_min(0))
    hit = correct & nonsticky
    # 首个读前选择完全由旧现场决定。更严格地只认进场后才调来的同类卡。
    reactive = hit & (calls != calls[:, :1])
    wrong = real & clean[i[:, None], b] & ~same.gather(1, b.clamp_min(0))
    mixed = real & ~clean[i[:, None], b]
    by_type = []
    for k in range(1, 4):
        index = d["kind"][i, t] == k
        by_type.append(dict(n=int(index.sum()), eligible=int(eligible[index].sum()),
                            hit=int(hit[index].any(1).sum()), wrong=int(wrong[index].any(1).sum())))
    delta = loss[i[:, None], window, 4] - loss[i[:, None], window, 3]
    return dict(n=len(t), eligible=int(eligible.sum()), created=len(time),
                knownCreated=int((d["kind"][row, time] == 0).sum()),
                pure=int(clean[row, time].sum()), full=int((created == CAPACITY).any(1).sum()),
                hit=int(hit.any(1).sum()), reactive=int(reactive.any(1).sum()),
                wrong=int(wrong.any(1).sum()),
                mixed=int(mixed.any(1).sum()), sticky=int((correct & ~nonsticky).any(1).sum()),
                any=int(real.any(1).sum()), byType=by_type,
                hitSteps=int(hit.sum()), wrongSteps=int(wrong.sum()),
                byAge=hit.sum(0).tolist(), deltaByAge=[mean(a) for a in delta.T],
                improved=int((delta < 0).sum()), harmed=int((delta > 0).sum()))


def report(d):
    novel = d["kind"] > 0
    early = novel & d["returning"] & (d["age"] < 4)
    fresh = novel & ~d["returning"] & (d["age"] < 4)
    loss = -d["prob"].log()
    chase = -d["chase"].log()
    answer, truth, p = d["answer"], d["truth"], d["post"][..., -1]
    correct, wait = answer == truth[..., None], answer == -1
    wrong = ~correct & ~wait
    matched = int((~wait).sum((0, 1)).min())
    scores = []
    for i in range(len(METHODS)):
        a, b = loss[..., i], chase[..., i]
        scores.append(dict(loss=mean(a), chaseLoss=mean(b), early=mean(a[early]),
                           fresh=mean(a[fresh]), earlyChase=mean(b[early]),
                           known=mean(a[~novel]), novel=mean(a[novel]),
                           byType=[mean(a[early & (d["kind"] == k)]) for k in range(1, 4)],
                           brier=mean((p[..., i]-truth)**2),
                           answers=[int(x[..., i].sum()) for x in (correct, wrong, wait)],
                           matchedWrong=matched_errors(p[..., i], truth, matched),
                           total=6*PRICE*truth.numel()))
    comparison = {}
    for name, j, i in (("gate", 2, 1), ("temporary", 3, 2), ("reuse", 4, 3)):
        delta = loss[..., j]-loss[..., i]
        diff = chase[..., j]-chase[..., i]
        comparison[name] = dict(lamp=paired(delta), chase=paired(diff),
                                early=paired(delta[early].view(len(truth), -1)),
                                earlyJoint=paired((delta+diff)[early].view(len(truth), -1)),
                                wrong=paired(wrong[..., j].float()-wrong[..., i].float()))
    return dict(n=len(truth), matched=matched, scores=scores, detection=detection(d),
                reuse=recall(d, early, loss), comparison=comparison)


@torch.no_grad()
def batch(base, cal, seed, device="cuda", n=BENCHES):
    data, tape = prepare(base, n, seed, device, cal)
    log = run_methods(data, cal)
    assert data["hit"].shape == data["bits"].shape == (ROUNDS, n, 3)
    assert (data["design"].sort(-1).values.diff(dim=-1) > 0).all()
    assert all(torch.isfinite(log[k]).all() and (log[k] > 0).all() for k in ("prob", "chase"))
    return {k: v.transpose(0, 1).cpu() for k, v in {**log, **tape}.items()}


def evaluate_all():
    base = instruments("cuda")
    prev = json.loads(LAST.read_text("utf8"))
    history = summarize("cuda")
    parts, runs = [], []
    for seed, source in zip(SEEDS, prev["runs"], strict=True):
        d = batch(base, source["cal"], seed)
        parts.append(d)
        result = report(d)
        print(seed, [s["answers"] for s in result["scores"]], flush=True)
        runs.append(dict(seed=seed, cal=source["cal"], **result))
    pooled = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    summary = dict(methods=METHODS, kinds=KINDS, device=torch.cuda.get_device_name(),
                   history=history, runs=runs, rounds=ROUNDS, cal=runs[0]["cal"], **report(pooled))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
