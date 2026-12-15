"""Can a player calculate the future from how the forecast moves?

Plays the cheat on every task: look at the forecast for an hour twice, 4 hours apart, assume it slides toward the
actual by a fixed share, and solve for the actual. Compares its error with simply believing the latest forecast.
If the cheat is much better, the forecast leaks.

usage: uv run python experiments/leak_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from grid_dispatch.check import task_from_row
from grid_dispatch.world import H

DATA = Path(__file__).resolve().parents[1] / "src/grid_dispatch/data/v1"
# the share of the day-ahead error still left, h - now hours ahead, under each schedule an attacker might assume
SCHEDULES = {"over 6 hours": lambda d: np.clip(d / 6, 0, 1), "over 7 hours": lambda d: np.clip((d + 1) / 7, 0, 1)}


def main() -> None:
    believe = {"demand": [], "wind+solar": []}
    cheat = {s: {k: [] for k in believe} for s in SCHEDULES}
    for split in ("train", "test"):
        for line in (DATA / f"{split}.jsonl").open():
            t = task_from_row(json.loads(line))
            for now in range(4, H, 4):
                hours = np.arange(now + 1, min(now + 6, H))
                before, latest = t.forecast(now - 4), t.forecast(now)
                for i, (name, actual) in enumerate((("demand", t.demand), ("wind+solar", t.renew))):
                    scale = np.mean(t.demand)
                    f0, f1 = before[i][hours], latest[i][hours]
                    believe[name].append(np.abs(f1 - actual[hours]) / scale)
                    for s, left in SCHEDULES.items():
                        w0, w1 = left(hours - now + 4), left(hours - now)
                        solved = (w0 * f1 - w1 * f0) / (w0 - w1)
                        cheat[s][name].append(np.abs(solved - actual[hours]) / scale)
    for name in believe:
        b = np.concatenate(believe[name])
        print(f"{name}  (error as % of average demand, next 1-5 hours, {len(b):,} forecasts)")
        print(f"  believe the forecast        average error {100 * b.mean():5.2f}%   within 0.2% of the truth {100 * (b < 0.002).mean():5.1f}% of the time")
        for s in SCHEDULES:
            c = np.concatenate(cheat[s][name])
            print(f"  cheat, assuming {s}   average error {100 * c.mean():5.2f}%   within 0.2% of the truth {100 * (c < 0.002).mean():5.1f}% of the time")


if __name__ == "__main__":
    main()
