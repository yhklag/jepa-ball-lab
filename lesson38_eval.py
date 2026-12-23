"""同题、换开场、再换板。冻结模型，不用成功局筛选测试集。"""
import json
import time

import torch

from lesson20_train import precise_gpu
from lesson36_world import INTERVAL, LIMIT
from lesson37 import ACTORS, REPORT as PREVIOUS, WEIGHTS, control, load_models
from lesson38 import POLICIES, REPORT, WORLDS, play, run_experiment
from lesson38_world import exam

SETS = (("原题", 39601, 0), ("新开场", 39701, 0), ("随机挡板", 39801, 1))
N = 1024
BATCH = 256
# 第七项是单假设＋两步的补充消融，单列在实录中。
COMPARISONS = ((1, 0), (2, 1), (3, 2), (4, 2), (4, 6), (5, 4), (5, 0))


def collect(r, wall):
    """裁判事后计分。位置信息在这里才与隐藏真值比较。"""
    end = r["frames"]
    steps = r["steps"]
    actions = torch.stack([s["action"] for s in steps], 1)
    assert actions.norm(dim=-1).max() <= LIMIT+1e-5 and torch.isfinite(r["path"]).all()
    out = dict(hit=r["hit"], pushes=(end-1)//INTERVAL+1)
    if r["estimates"]:
        out.update(probes=steps[1]["probe"] & (end > INTERVAL),
                   gain=steps[1]["gain"], proposals=steps[1]["count"])
        for j, s in enumerate(r["estimates"], 1):
            alive = end > j*INTERVAL
            x, a, b = wall.unbind(1)
            l, h, u, v = s["bounds"].unbind(1)
            sx, sa, sb = s["walls"].mean(1).unbind(1)
            out[str(j)] = dict(alive=alive, known=alive & s["known"],
                               xerr=(sx-x).abs(), length=(sb-sa-b+a).abs(), width=s["width"],
                               covers=(l <= a) & (a <= h) & (u <= b) & (b <= v))
    return out


def join(batch):
    data = {}
    for k, v in batch[0].items():
        items = [r[k] for r in batch]
        if isinstance(v, dict):
            data[k] = join(items)
        elif torch.is_tensor(v):
            data[k] = torch.cat(items).cpu()
        else:
            data[k] = v
    return data


def average(t):
    return t.double().mean().item() if t.numel() else None


def summary(r):
    row = dict(hits=int(r["hit"].sum()), rate=average(r["hit"]), pushes=average(r["pushes"]),
               probes=0, ms=r["elapsed"]*1000/len(r["hit"]))
    if "gain" in r:
        row.update(probes=int(r["probes"].sum()), gain=average(r["gain"][r["pushes"] >= 2]),
                   candidates=r["proposals"])
        for key in ("1", "2"):
            s = r[key]
            k = s["known"]
            row["at"+str(int(key)*INTERVAL)] = dict(alive=int(s["alive"].sum()), known=int(k.sum()),
                                                   **{m: average(s[m][k]) for m in ("xerr", "length", "width", "covers")})
        # 只比较同一批到第 32 帧仍需行动、且第 16 帧已有定位的局。
        common = r["1"]["known"] & r["2"]["known"]
        row["paired"] = dict(n=int(common.sum()), **{
            m: [average(r[k][m][common]) for k in ("1", "2")] for m in ("width", "length")})
    return row


def compare(results):
    pairs = []
    for i, j in COMPARISONS:
        a, b = results[i], results[j]
        row = dict(new=i, base=j, saved=int((a["hit"] & ~b["hit"]).sum()),
                   lost=int((~a["hit"] & b["hit"]).sum()))
        if (i, j) in ((3, 2), (5, 4)):
            # 两个策略都能看到第二推结果，排除已经提前结束的局。
            both = a["2"]["known"] & b["2"]["known"] & a["probes"] & a["1"]["known"]
            row["both"] = int(both.sum())
            for key in ("length", "width"):
                row[key] = [average(r["2"][key][both]) for r in (b, a)]
        pairs.append(row)
    return pairs


@torch.no_grad()
def batch_exam(models, seed, random_wall, device, backend=None):
    opening, wall = exam(N, seed, random_wall, device)
    first = []
    results = []
    for policy in range(7):
        parts = []
        start = time.perf_counter()
        for i in range(0, N, BATCH):
            sl = slice(i, i+BATCH)
            r = play(models, tuple(z[sl] for z in opening), wall[sl], policy, backend)
            if policy == 0:
                first.append(r["path"][:, :INTERVAL])
            else:
                assert torch.equal(first[i//BATCH], r["path"][:, :INTERVAL])
            parts.append(collect(r, wall[sl]))
        result = join(parts)
        result["elapsed"] = time.perf_counter()-start
        results.append(result)
    return results


def evaluate(backend=None):
    engine = "cuda" if backend is None else "cpu"
    device = torch.cuda.get_device_name() if backend is None else backend.device
    print(device, flush=True)
    weights = torch.load(WEIGHTS, weights_only=True, map_location="cpu")["weights"]
    actors = torch.load(ACTORS, weights_only=True, map_location="cpu")
    old = json.loads(PREVIOUS.read_text("utf8"))
    batches = [[] for _ in SETS]
    for i, (group, team) in enumerate(zip(weights, actors, strict=True)):
        models = load_models(group, team, engine)
        opening, wall = exam(8, 38901, 1, engine)
        for policy in (0, 5):
            play(models, opening, wall, policy, backend)
        if backend is None:
            torch.cuda.synchronize()
        for j, (name, base, w) in enumerate(SETS):
            results = batch_exam(models, base+i, w, engine, backend)
            hits = [int(r["hit"].sum()) for r in results]
            print(name, base+i, hits, flush=True)
            if j < 2:
                prev = old[("runs", "freshRuns")[j]][i]
                assert prev["seed"] == base+i
                # 跨设备可能有临界动作差异，按本机同一后端逐局复核原控制器。
                opening, _ = exam(N, base+i, 0, engine)
                ref = control(models, opening, 4, 2)
                assert torch.equal(ref["hit"].cpu(), results[0]["hit"])
                results[0]["original"] = prev["control"][4]["hits"][2]
            batches[j].append(results)
    stats = []
    for (name, base, w), batches_per_set in zip(SETS, batches, strict=True):
        results = []
        for rows in zip(*batches_per_set, strict=True):
            r = join(rows)
            r["elapsed"] = sum(v["elapsed"] for v in rows)
            results.append(r)
        data = [summary(r) for r in results]
        stats.append(dict(name=name, n=N*len(weights), rows=data[:6], singleTwo=data[6],
                          pairs=compare(results), world=w, batches=[
                              dict(seed=base+i, hits=[int(x["hit"].sum()) for x in rr],
                                   original37=rr[0].get("original"))
                              for i, rr in enumerate(batches_per_set)]))
    return dict(device=device, stats=stats, worlds=WORLDS, policies=POLICIES)


def publish(result):
    cases = [dict(name="探测缩小范围", seed=51, world=1, goal=[23, 15]),
             dict(name="探测反而失手", seed=1, world=1, goal=[6, 7])]
    demo = run_experiment(1, 0, [6, 5])
    REPORT.write_text(json.dumps(dict(**result, cases=cases, **demo),
                                ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--amd", action="store_true", help="Windows 上用 AMD OpenCL 推演候选轨迹")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.amd:
        from contextlib import closing
        from lesson38_opencl import Planner
        with closing(Planner()) as gpu:
            publish(evaluate(gpu))
    else:
        with precise_gpu():
            publish(evaluate())
