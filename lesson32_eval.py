"""第三十二课。三批独立装置配对，校准、追球全额入账，最后才接触真值。"""
import json

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
from lesson31 import REPORT as PREVIOUS
from lesson31_eval import mean, paired
from lesson31_wiring import LABELS
from lesson32 import METHODS, PRICE, REPORT, masks, replay, run_methods
from lesson32_history import summarize, matrix
from lesson32_memory import infer
from lesson32_world import FAULTS, ROUNDS, prepare

SEEDS = (320102, 321102, 322102)
BENCHES = 64


def rescore(data, memory, log):
    """事后只对经验再用组实际购买的读数做可靠性加权，实验次数和顺序均不变。"""
    mass = memory["sensor"][:, :, None, :].expand(-1, -1, 2, -1) * .5
    for k, step in enumerate(log["steps"][4].transpose(0, 1).unbind(2)):
        pick, bit = step[..., 0].long(), step[..., 1].bool()
        p = data["table"].gather(-1, pick[..., None, None, None].expand(-1, -1, 2, 6, 1))[..., 0]
        likelihood = torch.where(bit[..., None, None], p, 1-p)
        live = log["count"][4].T > k
        mass = mass * torch.where(live[..., None, None], likelihood, 1.)
        mass /= mass.sum((2, 3), keepdim=True)
    return mass[:, :, 1].sum(-1).T


def collect(data, tape, mem, log, cal):
    actual = tape["actual"]
    changed, returning, age = masks(actual)
    post = torch.stack([m["post"] for m in mem])
    state = post.argmax(-1)
    ids = actual[None, ..., None].expand(len(mem), -1, -1, 1)
    prior = torch.stack([m["prior"] for m in mem]).gather(3, ids).squeeze(-1)
    # 回来前已存过真实组合，且换线前一刻选的是另一个组合。只按片段开头判资格。
    archive = mem[4]["archive"].gather(2, actual[..., None]).squeeze(-1)
    eligible = changed & returning & (archive > 0) & (state[4].roll(1, 0) != actual)
    count = log["count"]
    assert ((count >= 2) & (count <= 5)).all()
    assert torch.equal((3-count).cumsum(2), log["left"])
    assert log["left"].min() >= 0 and log["left"].max() <= 2
    assert (log["left"][:, :, -1] == 0).all()
    stamp = torch.arange(len(actual), device=actual.device)[:, None]
    early = (age < 4) & (stamp > age) & (stamp-age+4 <= len(actual))
    eligible &= early
    ten = infer(data["bits"], cal, 2, fixed=.10)["post"].argmax(-1)
    columns = dict(actual=actual.T, fast=tape["fast"].T, truth=tape["truth"].T,
                   changed=changed.T, old=(returning & early).T, fresh=(~returning & early).T,
                   returnStart=(returning & changed & early).T, eligible=eligible.T, ten=ten.T,
                   shadow=rescore(data, mem[4], log), pred=state.transpose(1, 2),
                   hazard=torch.stack([m["hazard"].T for m in mem]),
                   prior=prior.transpose(1, 2), count=count, prob=log["prob"], answer=log["answer"])
    return {k: x.cpu() for k, x in columns.items()}


def report(d):
    actual, truth = d["actual"], d["truth"]
    start = d["returnStart"]
    pred, p, ans = d["pred"], d["prob"], d["answer"]
    correct, wait = ans == truth, ans == -1
    wrong = ~correct & ~wait
    matched = int((~wait).sum((1, 2)).min())
    identified = pred == actual
    scores = []
    for i in range(len(METHODS)):
        hit = identified[i]
        fast = d["fast"][:, 1:]
        h = d["hazard"][i, :, 1:]
        scores.append(dict(joint=mean(hit), wire=mean(pred[i]//3 == actual//3),
                           fault=mean(pred[i]%3 == actual%3), slow=mean(h[~fast]), fast=mean(h[fast]),
                           old=mean(hit[d["old"]]), fresh=mean(hit[d["fresh"]]),
                           oldPrior=mean(d["prior"][i][start]), correct=mean(correct[i]),
                           wrong=mean(wrong[i]), wait=mean(wait[i]),
                           answered=mean(correct[i][~wait[i]]), brier=mean((p[i]-truth)**2),
                           answers=[int(v[i].sum()) for v in (correct, wrong, wait)],
                           total=PRICE*int((d["count"][i]+3).sum()),
                           matchedWrong=matched_errors(p[i], truth, matched)))
    # 对比有无历史库。统计每个回归片段前四轮内有没有重新认对。
    ii, tt = d["eligible"].nonzero(as_tuple=True)
    window = tt[:, None]+torch.arange(4)
    index = window.clamp_max(actual.size(1)-1)
    valid = (window < actual.size(1)) & (actual[ii[:, None], index] == actual[ii, tt, None])
    found = (identified[:, ii[:, None], index] & valid).any(2)
    old = d["old"]
    reuse = dict(returns=int(start.sum()), eligible=len(ii), firstFour=found.sum(1).tolist(),
                 oldN=int(old.sum()), freshN=int(d["fresh"].sum()),
                 helped=int((old & ~identified[3] & identified[4]).sum()),
                 hurt=int((old & identified[3] & ~identified[4]).sum()))
    q = d["shadow"]
    fixed = torch.where((q-.5).abs() >= .38, (q > .5).long(), -1)
    shadow = dict(answers=[int((fixed == truth).sum()), int(((fixed != truth) & (fixed >= 0)).sum()),
                           int((fixed < 0).sum())], matchedWrong=matched_errors(q, truth, matched),
                  brier=mean((q-truth)**2))
    code = wrong.long()+2*wait.long()
    comparison = dict(transfer=matrix(3*code[4]+code[5]),
                      adaptation=paired(identified[3].float()-identified[2].float()),
                      againstTen=paired(identified[3].float()-(d["ten"] == actual).float()),
                      bank=paired(identified[4].float()-identified[3].float()),
                      risk=paired(wrong[5].float()-wrong[4].float()))
    fixed10 = dict(joint=mean(d["ten"] == actual), slow=.1, fast=.1)
    pace = dict(slow=mean(d["changed"][:, 1:][~fast]), fast=mean(d["changed"][:, 1:][fast]))
    return dict(n=len(actual), switches=int(d["changed"].sum()), matched=matched,
                fixed10=fixed10, pace=pace,
                scores=scores, reuse=reuse, shadow=shadow, comparison=comparison)


def matched_errors(p, truth, n):
    # 事后等量作答诊断。只按置信度排序，平局保持台号、时间的固定顺序。
    order = (p-.5).abs().flatten().argsort(descending=True, stable=True)
    return int(((p > .5) != truth.bool()).flatten()[order[:n]].sum())


@torch.no_grad()
def batch(base, cal, seed, device="cuda", n=BENCHES):
    data, tape = prepare(base, n, seed, device, cal)
    return collect(data, tape, *run_methods(data, tape, cal), cal)


def evaluate_all():
    base = instruments("cuda")
    prev = json.loads(PREVIOUS.read_text("utf8"))
    history = summarize(base, prev, "cuda", REPORT.with_name("lesson32_errors.csv"))
    parts, runs = [], []
    for seed, source in zip(SEEDS, prev["runs"], strict=True):
        d = batch(base, source["cal"], seed)
        parts.append(d)
        result = report(d)
        print(seed, [s["answers"] for s in result["scores"]], flush=True)
        runs.append(dict(seed=seed, cal=source["cal"], **result))
    pooled = {k: torch.cat([p[k] for p in parts], dim=parts[0][k].ndim-2) for k in parts[0]}
    summary = dict(methods=METHODS, labels=LABELS, faults=FAULTS, device=torch.cuda.get_device_name(),
                   history=history, runs=runs, rounds=ROUNDS, cal=runs[0]["cal"], **report(pooled))
    demo = replay(7, summary)
    REPORT.write_text(json.dumps(demo, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        evaluate_all()
