"""API web + tablero. Ejecutar: uvicorn app.api:app --host 0.0.0.0 --port 8000"""
import json
import logging
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import backtest, config, db, features, ladder, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="NBA Predictor")
STATIC = Path(__file__).parent / "static"
db.init()
_lock = threading.Lock()


@app.on_event("startup")
def _start_scheduler():
    if not getattr(app.state, "no_scheduler", False):
        from .scheduler import start
        start()


def snapshot(con, date):
    games = db.rows(con, "SELECT * FROM games WHERE date=? ORDER BY start_time", (date,))
    preds = db.rows(con, """SELECT p.*, g.home, g.away FROM predictions p JOIN games g ON g.id=p.game_id
                            WHERE g.date=?""", (date,))
    for p in preds:
        p["model_probs"] = json.loads(p["model_probs"])
    by_game = {}
    for p in preds:
        by_game.setdefault(p["game_id"], []).append(p)
    for g in games:
        g["predictions"] = by_game.get(g["id"], [])
        g["context"] = db.get_meta(con, f"ctx:{g['id']}")
    perf = db.rows(con, "SELECT * FROM model_perf ORDER BY market, brier")
    lad_s = ladder.suggest(con, date)
    lad_c = ladder.current(con)
    p_ref = lad_s["best"]["conservative"] if lad_s.get("best") else 0.80
    record = db.rows(con, """SELECT grade, market, COUNT(*) n, SUM(result='win') w, SUM(result='loss') l
                             FROM predictions WHERE result IN ('win','loss') GROUP BY grade, market""")
    nxt = con.execute("SELECT MIN(date) d FROM games WHERE date>? AND status='pre'", (date,)).fetchone()
    return {
        "date": date, "games": games, "next_date": nxt["d"] if nxt else None,
        "top": sorted([p for p in preds if p["price"] and p["calibrated"] >= 0.5], key=lambda p: (-p["confidence"], -(p["edge"] or 0)))[:25],
        "perf": perf, "calibration": db.rows(con, "SELECT * FROM calibration"),
        "backtest": db.get_meta(con, "backtest"), "ladder": {"suggest": lad_s, "state": lad_c,
                                                            "survival": ladder.survival_table(p_ref)},
        "record": record,
        "injuries": db.rows(con, "SELECT * FROM injuries ORDER BY team"),
        "news": db.rows(con, "SELECT * FROM news ORDER BY published DESC LIMIT 30"),
        "meta": {"last_predict": db.get_meta(con, "last_predict"), "odds_quota": db.get_meta(con, "odds_quota"),
                 "last_cycle": db.get_meta(con, "last_cycle")},
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/snapshot")
def api_snapshot(date: str | None = None):
    with db.session() as con:
        return snapshot(con, date or features.today_str())


@app.get("/api/game/{game_id}")
def api_game(game_id: str):
    with db.session() as con:
        g = con.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
        if not g:
            raise HTTPException(404)
        return {"game": dict(g), "context": db.get_meta(con, f"ctx:{game_id}"),
                "predictions": db.rows(con, "SELECT * FROM predictions WHERE game_id=?", (game_id,)),
                "odds": db.rows(con, "SELECT * FROM odds WHERE game_id=?", (game_id,))}


@app.post("/api/refresh")
def api_refresh():
    if not _lock.acquire(blocking=False):
        return {"status": "en curso"}
    try:
        return pipeline.run_cycle()
    finally:
        _lock.release()


@app.post("/api/backtest")
def api_backtest():
    with db.session() as con:
        return backtest.run(con)


class Start(BaseModel):
    stake: float
    goal_steps: int = 10


class Place(BaseModel):
    date: str
    legs: list[dict]


@app.post("/api/ladder/start")
def api_ladder_start(s: Start):
    with db.session() as con:
        ladder.start(con, s.stake, s.goal_steps)
        return ladder.current(con)


@app.post("/api/ladder/place")
def api_ladder_place(p: Place):
    with db.session() as con:
        try:
            ladder.place(con, p.date, p.legs)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return ladder.current(con)


@app.post("/api/ladder/cashout")
def api_ladder_cashout():
    with db.session() as con:
        ladder.cash_out(con)
        return ladder.current(con)


@app.get("/api/config")
def api_config():
    return {"ladder_target": config.LADDER_TARGET, "odds_key": bool(config.ODDS_API_KEY),
            "props": config.PROPS_ENABLED, "tz": config.TIMEZONE}
