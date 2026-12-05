"""Play one live shift from the command line, one tool call per command (for agents driven by a person or a harness).

The shift is saved between commands, so an agent can play it through a shell without writing code.

usage:
  play.py SESSION --init TASK_ID [--tasks PATH]   start a session (refuses if it exists)
  play.py SESSION system | status | forecast | advance
  play.py SESSION simulate '<json list of orders>' [--until H]
  play.py SESSION act '<json list of orders>'
  play.py SESSION --finish                          run out the rest of the day on current orders and print the score

The score is never shown to the player: it is written to SESSION/result.json when the day ends.
Every command and its output is appended to SESSION/log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

from grid_dispatch.check import task_from_row
from grid_dispatch.shift import Shift
from grid_dispatch.world import World

ROOT = Path(__file__).resolve().parent / "sessions"
DEFAULT_TASKS = Path(__file__).resolve().parents[1] / "src/grid_dispatch/data/v1/train.jsonl"


def load(d: Path) -> Shift:
    return pickle.loads((d / "state.pkl").read_bytes())


def save(d: Path, shift: Shift) -> None:
    tmp = d / "state.pkl.tmp"
    tmp.write_bytes(pickle.dumps(shift))
    tmp.replace(d / "state.pkl")


def record(d: Path, shift: Shift) -> None:
    res = shift.result()
    row = json.loads((d / "task.json").read_text())
    res["baseline_scores"] = {p: b["score"] for p, b in row["reference"]["baselines"].items()}
    res["task_id"] = row["id"]
    (d / "result.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("command", nargs="?")
    ap.add_argument("orders", nargs="?")
    ap.add_argument("--until", type=int, default=24)
    ap.add_argument("--init")
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ap.add_argument("--finish", action="store_true")
    a = ap.parse_args()
    d = ROOT / a.session

    if a.init:
        if d.exists():
            sys.exit(f"session {a.session} already exists")
        row = next(r for r in map(json.loads, a.tasks.read_text().splitlines()) if r["id"] == a.init)
        d.mkdir(parents=True)
        (d / "task.json").write_text(json.dumps(row))
        save(d, Shift(World(task_from_row(row)), row["reference"]))
        print(f"session {a.session} ready on {a.init}")
        return

    if not (d / "state.pkl").exists():
        sys.exit(f"no session {a.session}")
    shift = load(d)

    if a.finish:
        while shift.w.now < 24:
            shift.advance_clock()
        save(d, shift)
        record(d, shift)
        print((d / "result.json").read_text())
        return

    cmd = a.command
    try:
        if cmd == "system":
            out = shift.get_system()
        elif cmd == "status":
            out = shift.get_status()
        elif cmd == "forecast":
            out = shift.get_forecast()
        elif cmd == "advance":
            out = shift.advance_clock()
        elif cmd in ("simulate", "act"):
            if shift.w.now >= 24:
                out = "The day is over."
            else:
                orders = json.loads(a.orders or "[]")
                if isinstance(orders, dict):
                    orders = [orders]
                out = shift.simulate(orders, a.until) if cmd == "simulate" else shift.act(orders)
        else:
            out = "commands: system, status, forecast, simulate '<orders>' [--until H], act '<orders>', advance"
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as e:
        out = f"error: {e!r}"

    if shift.w.now >= 24 and not (d / "result.json").exists():
        record(d, shift)
        out += "\nYour shift is complete and the result has been recorded."
    save(d, shift)
    with (d / "log.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.time(), "cmd": cmd, "orders": a.orders, "until": a.until, "now": shift.w.now,
                            "out": out}) + "\n")
    print(out)


if __name__ == "__main__":
    main()
