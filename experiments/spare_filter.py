"""How many tasks can be solved by a dumb "always keep X MW spare" rule?

The rule: at every step, start the cheapest units until committed capacity is X MW above the forecast net load.
It never stops a unit and uses one fixed battery schedule (charge 00-04, discharge 17-21). Every task is played
at each X in the same simulator and scored like an agent. A task survives a threshold if no X scores above it.

usage: uv run python experiments/spare_filter.py
"""

from __future__ import annotations

import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from grid_dispatch.check import task_from_row
from grid_dispatch.grading import score
from grid_dispatch.world import H, World

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src/grid_dispatch/data/v1"
OUT = ROOT / "experiments/results/spare_filter.json"
FEW = [250, 500, 700, 900]
MANY = sorted({*range(0, 1300, 100), *FEW})
THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8]


def play(row: dict, spare: float) -> float:
    w = World(task_from_row(row))
    t = w.task
    while w.now < H:
        demand, renew = t.forecast(w.now)
        trips = w.known_trips()
        for u in sorted(t.units, key=lambda u: u.marginal()):
            short = demand - renew + spare > sum(x.pmax * w.sched[x.id] for x in t.units)
            short[: w.now] = False
            if not short.any():
                break
            if u.id in trips:
                continue
            for start in range(w.now, H):   # the earliest start the unit's rules allow
                x = w.sched[u.id].copy()
                if x[start:].all():
                    break
                x[start:] = 1
                if not w.set_schedule(u.id, x):
                    break
        battery = np.zeros(H)
        battery[0:4] = -t.battery.power
        battery[17:21] = t.battery.power
        w.set_battery(battery)
        w.advance(t.step)
    ref = row["reference"]
    return score(w.total(), w.shed_mwh, ref["cost"], ref["shed_mwh"], ref["demand_mwh"])[0]


def run(item: tuple[str, dict]) -> dict:
    split, row = item
    return {"id": row["id"], "split": split, "trips": len(row["world"].get("trips", {})),
            "scores": {x: round(play(row, x), 4) for x in MANY}}


def main() -> None:
    items = [(s, json.loads(line)) for s in ("train", "test") for line in (DATA / f"{s}.jsonl").open()]
    with Pool() as pool:
        rows = pool.map(run, items, chunksize=4)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))

    n = len(rows)
    for name, grid in (("4 values (250/500/700/900)", FEW), (f"{len(MANY)} values (0-1200)", MANY)):
        best = np.array([max(r["scores"][x] for x in grid) for r in rows])
        print(f"\n{name}: best-rule score per task, mean {best.mean():.2f}, median {np.median(best):.2f}")
        for th in THRESHOLDS:
            keep = best <= th
            split = Counter(r["split"] for r, k in zip(rows, keep) if k)
            print(f"  drop if > {th}: {keep.sum():3d} / {n} survive  (train {split['train']}, test {split['test']})")
    print("\nbest single value for all tasks:")
    x = max(MANY, key=lambda x: np.mean([r["scores"][x] for r in rows]))
    print(f"  {x} MW -> mean score {np.mean([r['scores'][x] for r in rows]):.2f}")


if __name__ == "__main__":
    main()
