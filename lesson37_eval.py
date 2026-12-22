"""第三十七课。先在第 36 课同题复核，再独立换题。按窗口和按局分别计分。"""
import json

import torch

from lesson4 import frozen_encoder
from lesson36 import REPORT as PREVIOUS
from lesson20_train import precise_gpu
from lesson36_world import INTERVAL, LIMIT, TARGET_RADIUS, WORLDS, scene
from lesson37 import ACTORS, POLICIES, REPORT, control, execute, flight, interactive, load_models, run_experiment
from lesson37_model import BATCH, MAIN, METHODS, SEEDS, TRAIN, UPDATES, WEIGHTS, train_all

N = 1024


def avg(values):
    return values.double().mean(0).tolist()


def measure(models, opening, world):
    f = flight(models, opening, world)
    path = f["path"]
    end = torch.stack([(x[:, -1]-path[:, -1]).norm(dim=-1) for x in f["forecasts"]], 1)
    dense = torch.stack([(x-path).norm(dim=-1) for x in f["forecasts"][4:]], 1)
    methods = (f["forecasts"][MAIN], f["reset"], f["corrected"])
    errors = torch.stack([(x-path).norm(dim=-1) for x in methods], 1)
    assert torch.equal(errors[:, 0, :INTERVAL], errors[:, 2, :INTERVAL])
    assert torch.isfinite(errors).all() and torch.isfinite(end).all() and torch.isfinite(dense).all()
    start = f["feedback"][0]
    seen = dict(end=avg(end), within=avg(end <= TARGET_RADIUS), mean=avg(dense.mean(2)),
                checkpoints=avg(dense[:, :, 15::16]), post=avg(errors[:, :, INTERVAL:].mean(2)),
                final=avg(errors[:, :, -1]), alarm=avg(start["alarm"]),
                modes=[int((start["kind"] == k).sum()) for k in range(4)])
    if world == 4:
        # 撤板重放只用于事后归因。尚未撞板的开场没有可见证据。
        clear, _ = execute(*opening[:2], f["action"], 0, INTERVAL)
        touched = (clear-path[:, :INTERVAL]).abs().amax((1, 2)) > 1e-4
        detected = start["kind"] == 3
        seen.update(collisions=int(touched.sum()), detected=int((detected & touched).sum()),
                    falseWall=int((detected & ~touched).sum()))
    plays = [control(models, opening, world, i) for i in range(len(POLICIES))]
    for r in plays:
        assert r["actions"].norm(dim=-1).max() <= LIMIT+1e-5
        assert torch.equal(r["actions"][:, 0], f["action"])
        assert torch.equal(r["path"][:, :INTERVAL], path[:, :INTERVAL])
    hit = torch.stack([p["hit"] for p in plays], 1)
    frames = torch.stack([p["frames"] for p in plays], 1)
    assert torch.equal(frames[:, 0] <= INTERVAL, frames[:, 2] <= INTERVAL)
    before, planner, corrected = hit.unbind(1)
    task = dict(rates=avg(hit), hits=hit.sum(0).tolist(), pushes=avg((frames-1)//INTERVAL+1),
                saved=int((corrected & ~planner).sum()), lost=int((~corrected & planner).sum()),
                vs36Saved=int((corrected & ~before).sum()), vs36Lost=int((~corrected & before).sum()))
    return seen, task


@torch.no_grad()
def exam(models, seed, device="cuda"):
    predictions, scores = [], []
    for world in range(5):
        opening = tuple(x.to(device) for x in scene(N, seed, world))
        a, b = measure(models, opening, world)
        predictions.append(a)
        scores.append(b)
    return dict(seed=seed, open=predictions, control=scores)


def summarize(runs, device):
    out = dict(n=N*len(runs), seeds=SEEDS, device=device)
    for part in ("open", "control"):
        rows = []
        for batch in zip(*(r[part] for r in runs), strict=True):
            row = {}
            for key in batch[0]:
                if key in ("hits", "saved", "lost", "vs36Saved", "vs36Lost", "modes",
                           "collisions", "detected", "falseWall"):
                    row[key] = torch.tensor([d[key] for d in batch]).sum(0).tolist()
                else:
                    row[key] = avg(torch.tensor([d[key] for d in batch], dtype=torch.float64))
            rows.append(row)
        out[part] = rows
    return out


def evaluate(data):
    actors = torch.load(ACTORS, weights_only=True, map_location="cpu")
    previous = json.loads(PREVIOUS.read_text("utf8"))["runs"]
    old, fresh = [], []
    for i, (states, group, row) in enumerate(zip(data["weights"], actors, previous, strict=True)):
        models = load_models(states, group, "cuda")
        result = exam(models, row["seed"])
        assert [s["hits"][0] for s in result["control"]] == row["rows"][3]["hits"]
        old.append(result)
        fresh.append(exam(models, 39701+i))
        print(SEEDS[i], [s["hits"] for s in result["control"]], flush=True)
    stats, check = [summarize(r, torch.cuda.get_device_name()) for r in (old, fresh)]
    interactive.cache_clear()
    demo = run_experiment(7, 3, [24, 9])
    report = dict(methods=METHODS, policies=POLICIES, worlds=WORLDS, radius=TARGET_RADIUS, stats=stats,
                  runs=old, fresh=check, freshRuns=fresh, training=dict(samples=TRAIN, batch=BATCH,
                  updates=UPDATES, curves=data["curves"]), **demo)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")), "utf8")


if __name__ == "__main__":
    torch.cuda.init()
    torch.set_num_threads(3)
    with precise_gpu():
        encoder = frozen_encoder()[0].to("cuda")
        trained = train_all(encoder, "cuda")
        torch.save(trained, WEIGHTS)
        evaluate(trained)
