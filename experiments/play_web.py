"""Play a grid_dispatch shift yourself in the browser.

usage:  uv run python experiments/play_web.py [--port 8800] [--tasks PATH]
then open http://localhost:8800

Serves play_web.html and a small JSON API over the same Shift/World the AI plays, so the rules, the
tools' budget (3 simulate calls per 4-hour step) and the scoring are identical. The truth (real demand,
real renewables, which plants will trip) never leaves the server; the page only sees what the AI sees.
The score is shown when the day ends, and every finished day is saved to experiments/web_sessions/.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from grid_dispatch.check import task_from_row
from grid_dispatch.shift import SIMULATE_PER_STEP, Shift
from grid_dispatch.world import H, VOLL, World

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE.parents[0] / "src/grid_dispatch/data/v1/train.jsonl"
SAVE = HERE / "web_sessions"

# The 5 hardest benchmarked train days, with what the two models scored (README table).
DAYS = [
    ("MISO-2024-07-29-c590", "MISO", "2024-07-29", {"DeepSeek V4.1 Flash": 1.00, "Nemotron Lightning 3.5": 0.02}),
    ("SWPP-2024-04-01-c243", "SPP", "2024-04-01", {"DeepSeek V4.1 Flash": 0.64, "Nemotron Lightning 3.5": 0.00}),
    ("ERCO-2024-11-13-c1058", "ERCOT", "2024-11-13", {"DeepSeek V4.1 Flash": 0.15, "Nemotron Lightning 3.5": 0.00}),
    ("ERCO-2024-02-28-c1178", "ERCOT", "2024-02-28", {"DeepSeek V4.1 Flash": 0.09, "Nemotron Lightning 3.5": 0.00}),
    ("SWPP-2024-12-31-c885", "SPP", "2024-12-31", {"DeepSeek V4.1 Flash": 0.07, "Nemotron Lightning 3.5": 0.58}),
]

LOCK = threading.Lock()
ROWS: dict[str, dict] = {}
SESSIONS: dict[str, dict] = {}


# ---------------------------------------------------------------------- views
def _unit_views(shift: Shift) -> list[dict]:
    w, t = shift.w, shift.w.task
    trips = w.known_trips()
    out = []
    for u in t.units:
        state, n, p = w.status_before(u.id)
        tripped = trips.get(u.id)
        stop = max(w.now, w.now + u.min_up - n) if state else None
        start = max(w.now + u.lead, w.now + u.min_down - n) if not state else None
        out.append({
            "id": u.id, "kind": u.kind, "pmin": u.pmin, "pmax": u.pmax, "ramp": u.ramp, "min_up": u.min_up,
            "min_down": u.min_down, "lead": u.lead, "startup_cost": u.startup_cost,
            "cost_pmin": u.curve[0][1], "marginal": round(u.marginal(), 1),
            "on_now": bool(state), "output": round(float(p), 1), "tripped": tripped,
            "can_stop_from": stop, "can_start_from": start,
            "sched": [int(x) for x in w.sched[u.id]],
            "real_on": [int(x) for x in w.on[u.id][: w.now]],
            "real_p": [round(float(x), 1) for x in w.p[u.id][: w.now]],
        })
    return out


def view(sid: str) -> dict:
    s = SESSIONS[sid]
    shift: Shift = s["shift"]
    w, t = shift.w, shift.w.task
    dem, ren = t.forecast(w.now)
    b = t.battery
    return {
        "sid": sid, "id": t.id, "ba": t.ba, "date": t.date, "step": t.step, "now": w.now, "done": w.now >= H,
        "voll": VOLL, "sim_left": shift.sim_left, "sim_per_step": SIMULATE_PER_STEP,
        "cost": {**{k: round(v, 2) for k, v in w.cost.items()}, "total": round(w.total(), 2)},
        "shed_mwh": round(w.shed_mwh, 2), "starts": w.starts, "soc": round(w.soc, 1),
        "battery": {"power": b.power, "energy": b.energy, "eff": b.eff},
        "battery_plan": [float(x) for x in w.battery_plan],
        "demand": [round(float(x), 1) for x in dem], "renew": [round(float(x), 1) for x in ren],
        "units": _unit_views(shift),
        "log": [{"from": r["from"], "to": r["to"], "trips": r.get("trips", []), "hours": [
            {k: round(float(v), 2) for k, v in x.items()} for x in r["hours"]]} for r in w.log],
        "result": s.get("result"),
    }


# ---------------------------------------------------------------------- actions
def new_session(task_id: str) -> str:
    row = ROWS[task_id]
    sid = uuid.uuid4().hex[:10]
    SESSIONS[sid] = {"shift": Shift(World(task_from_row(row)), row["reference"]), "row": row, "t0": time.time(), "orders": []}
    return sid


def validate(sid: str, orders: list[dict]) -> list[dict]:
    """Check each order on a throwaway copy of the world (no budget used, nothing changes)."""
    shift = SESSIONS[sid]["shift"]
    probe = copy.deepcopy(shift)
    return [{"order": a, "msg": m, "ok": m.endswith("ok") or m.startswith("battery plan set")}
            for a in orders for m in [probe.act([a])]]


def act(sid: str, orders: list[dict]) -> list[dict]:
    s = SESSIONS[sid]
    shift: Shift = s["shift"]
    res = []
    for a in orders:
        m = shift.act([a])
        res.append({"order": a, "msg": m, "ok": m.endswith("ok") or m.startswith("battery plan set")})
        s["orders"].append({"at": shift.w.now, "order": a, "msg": m})
    return res


def simulate(sid: str, orders: list[dict]) -> dict:
    """Same as Shift.simulate, but returns numbers instead of text (and spends one of the step's calls)."""
    shift: Shift = SESSIONS[sid]["shift"]
    if shift.sim_left <= 0:
        return {"error": "No checks left this step: advance the clock to get more."}
    shift.sim_left -= 1
    w = shift.w
    dem, ren = w.task.forecast(w.now)
    w2 = copy.deepcopy(w)
    w2.task = dataclasses.replace(w.task, demand=dem, renew=ren, trips=w.known_trips())
    before = w2.total()
    msgs = shift._apply(w2, orders)
    rows = []
    while w2.now < H:
        h = w2.now
        rep = w2.advance(1)["hours"][0]
        reserve = sum(min(u.pmax - w2.p[u.id][h], u.ramp) for u in w2.task.units if w2.on[u.id][h])
        rows.append({"hour": h, "demand": round(rep["demand"], 1), "shed": round(rep["shed"], 1),
                     "reserve": round(float(reserve), 1), "fuel": round(rep["fuel"], 1), "battery": round(rep["battery"], 1)})
    return {"msgs": msgs, "rows": rows, "cost": round(w2.total() - before, 2), "shed_mwh": round(w2.shed_mwh - w.shed_mwh, 1),
            "sim_left": shift.sim_left}


def advance(sid: str) -> dict:
    s = SESSIONS[sid]
    shift: Shift = s["shift"]
    text = shift.advance_clock()
    if shift.w.now >= H and "result" not in s:
        finish(sid)
    return {"text": text}


def finish(sid: str) -> None:
    s = SESSIONS[sid]
    shift: Shift = s["shift"]
    res = shift.result()
    row = s["row"]
    res["task_id"] = row["id"]
    res["baseline_scores"] = {p: b["score"] for p, b in row["reference"]["baselines"].items()}
    res["models"] = next((d[3] for d in DAYS if d[0] == row["id"]), {})
    s["result"] = res
    SAVE.mkdir(exist_ok=True)
    (SAVE / f"{row['id']}-{int(time.time())}.json").write_text(json.dumps({**res, "orders": s["orders"]}, indent=1))


# ---------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (HERE / "play_web.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/days":
            days = []
            for tid, ba, date, models in DAYS:
                row = ROWS[tid]
                days.append({"id": tid, "ba": ba, "date": date, "models": models,
                             "trips": 0 if not row["world"]["trips"] else len(row["world"]["trips"])})
            return self._send(200, json.dumps(days).encode())
        self._send(404, b"{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            with LOCK:
                out = self.route(self.path, body)
            self._send(200, json.dumps(out).encode())
        except (KeyError, ValueError, TypeError) as e:
            self._send(400, json.dumps({"error": repr(e)}).encode())

    def route(self, path: str, b: dict):
        if path == "/api/new":
            if b["task"] not in {d[0] for d in DAYS}:
                raise KeyError("unknown task")
            return view(new_session(b["task"]))
        sid = b["sid"]
        if sid not in SESSIONS:
            raise KeyError("unknown session")
        done = SESSIONS[sid]["shift"].w.now >= H
        if path == "/api/state":
            return view(sid)
        if done:
            return {"error": "The day is over.", "state": view(sid)}
        orders = b.get("orders") or []
        if path == "/api/validate":
            return {"results": validate(sid, orders)}
        if path == "/api/act":
            return {"results": act(sid, orders), "state": view(sid)}
        if path == "/api/simulate":
            return {**simulate(sid, orders), "state": view(sid)}
        if path == "/api/advance":
            res = act(sid, orders) if orders else []
            if any(not r["ok"] for r in res):   # don't run the clock on orders that were refused
                return {"results": res, "advanced": False, "state": view(sid)}
            return {"results": res, "advanced": True, **advance(sid), "state": view(sid)}
        raise KeyError(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    a = ap.parse_args()
    want = {d[0] for d in DAYS}
    for line in a.tasks.read_text().splitlines():
        r = json.loads(line)
        if r["id"] in want:
            ROWS[r["id"]] = r
    missing = want - set(ROWS)
    if missing:
        raise SystemExit(f"tasks not found in {a.tasks}: {sorted(missing)}")
    print(f"grid dispatch: open http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
