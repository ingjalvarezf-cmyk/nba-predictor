"""API web + tablero. Ejecutar: uvicorn app.api:app --host 0.0.0.0 --port 8000"""
import json
import re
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


def results_map(con, days=21):
    """Resultados de pronósticos liquidados (para liquidar la escalera guardada en el navegador)."""
    rows = db.rows(con, """SELECT p.game_id, p.market, p.selection, p.player, p.result FROM predictions p
                           JOIN games g ON g.id=p.game_id WHERE p.result IS NOT NULL AND g.date>=date('now', ?)""",
                   (f"-{days} day",))
    return {f"{r['game_id']}|{r['market']}|{r['selection']}|{r['player']}": r["result"] for r in rows}


NEG = {"lesion": "lesión", "lesionado": "lesión", "injur": "lesión", "ruled out": "baja", "sidelined": "baja",
       "out for": "baja", "doubt": "duda", "baja": "baja", "suspend": "sanción", "suspension": "sanción", "ban": "sanción",
       "sancion": "sanción", "red card": "expulsión", "expuls": "expulsión", "sacked": "cambio de técnico", "sack": "cambio de técnico",
       "fired": "cambio de técnico", "destitu": "cambio de técnico", "cesad": "cambio de técnico", "crisis": "crisis",
       "illness": "enfermedad", "virus": "enfermedad", "hamstring": "lesión", "knee": "lesión", "ankle": "lesión",
       "surgery": "lesión", "cirugia": "lesión", "rotation": "rotaciones", "rest players": "rotaciones"}
POS = {"returns": "regreso", "return from": "regreso", "back in training": "regreso", "fit again": "regreso",
       "boost": "refuerzo", "available again": "regreso", "recovered": "regreso", "regresa": "regreso",
       "recupera": "regreso", "de alta": "regreso", "new manager": "nuevo técnico", "appointed": "nuevo técnico"}
GENERIC = {"united", "city", "real", "club", "athletic", "sporting", "deportivo", "atletico", "inter", "borussia",
           "olympique", "stade", "town", "rovers", "wanderers", "hotspur", "albion", "calcio", "femenil",
           "state", "new", "los", "angeles", "san", "york", "golden", "trail"}


def _plain(t):
    import unicodedata
    return unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()


def relevant_news(con, games, days=5):
    """Lesiones con impacto estimado de los equipos que juegan + noticias recientes que hablan de
    lesiones, sanciones, cambios de técnico o regresos de esos equipos."""
    items = []
    for g in games:
        ctx = db.get_meta(con, f"ctx:{g['id']}") or {}
        for side, team in (("inj_list_home", g["home"]), ("inj_list_away", g["away"])):
            for inj in ctx.get(side, []) or []:
                if (inj.get("impact") or 0) >= 0.3:
                    items.append({"game_id": g["id"], "partido": f"{g['away']} @ {g['home']}", "equipo": team,
                                  "efecto": "desventaja", "motivo": f"lesión: {inj['status']} · −{inj['impact']} pts estimados",
                                  "headline": f"{inj['player']} ({inj['status']})", "description": "", "link": None,
                                  "published": None, "tipo": "lesion", "impacto": inj["impact"]})
    items.sort(key=lambda x: (x["partido"], -x["impacto"]))
    return items + _news_matches(con, games, days)


def _news_matches(con, games, days=5):
    """Noticias recientes que mencionan a un equipo de los partidos y que pueden mover el pronóstico
    (lesiones, sanciones, cambios de técnico, regresos). Clasificación por palabras clave."""
    if not games:
        return []
    news = db.rows(con, "SELECT * FROM news WHERE published>=date('now', ?) ORDER BY published DESC", (f"-{days} day",))
    keys = []
    for g in games:
        for team in (g["home"], g["away"]):
            toks = [t for t in _plain(team).replace(".", " ").split() if len(t) >= 4 and t not in GENERIC]
            keys.append((g, team, _plain(team), max(toks, key=len) if toks else None))
    out, seen = [], set()
    for nw in news:
        text = _plain(" ".join([nw.get("headline") or "", nw.get("description") or "", nw.get("teams") or ""]))
        neg = sorted({v for k, v in NEG.items() if re.search(r"\b" + re.escape(k), text)})
        pos = sorted({v for k, v in POS.items() if re.search(r"\b" + re.escape(k), text)})
        if not neg and not pos:
            continue
        for g, team, full, tok in keys:
            if (full in text or (tok and f" {tok}" in f" {text}")) and (nw["id"], g["id"]) not in seen:
                seen.add((nw["id"], g["id"]))
                out.append({"game_id": g["id"], "partido": f"{g['away']} @ {g['home']}", "equipo": team, "tipo": "noticia",
                            "efecto": "desventaja" if neg else "ventaja", "motivo": ", ".join(neg or pos),
                            "headline": nw["headline"], "description": nw["description"], "link": nw["link"],
                            "published": nw["published"]})
    return out[:40]


def snapshot(con, date, with_results=True):
    games = db.rows(con, "SELECT * FROM games WHERE date=? ORDER BY start_time", (date,))
    preds = db.rows(con, """SELECT p.*, g.home, g.away FROM predictions p JOIN games g ON g.id=p.game_id
                            WHERE g.date=?""", (date,))
    for p in preds:
        p["model_probs"] = json.loads(p["model_probs"])
    # puntos reales de cada jugador en props ya liquidados
    from .models.props_model import norm_name
    box = {}
    for p in preds:
        if p["market"].startswith("player_") and p["result"] in ("win", "loss", "void"):
            if p["game_id"] not in box:
                box[p["game_id"]] = {norm_name(r["player"]): r for r in db.rows(
                    con, "SELECT player, pts, reb, ast, fg3m, minutes FROM player_box WHERE game_id=?", (p["game_id"],))}
            r = box[p["game_id"]].get(norm_name(p["player"]))
            stat = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}.get(p["market"])
            p["actual"] = r[stat] if r and stat and (r["minutes"] or 0) > 0 else None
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
    # props: solo el lado que el modelo favorece (el otro lado es su espejo y daría 50 % siempre)
    props_record = db.rows(con, """SELECT g.date, SUM(p.result='win') w, SUM(p.result='loss') l,
                                          AVG(p.calibrated) avg_p
                                   FROM predictions p JOIN games g ON g.id=p.game_id
                                   WHERE p.market='player_points' AND p.result IN ('win','loss') AND p.calibrated>0.5
                                   GROUP BY g.date ORDER BY g.date""")
    nxt = con.execute("SELECT MIN(date) d FROM games WHERE date>? AND status='pre'", (date,)).fetchone()
    return {
        "date": date, "games": games, "next_date": nxt["d"] if nxt else None,
        "top": sorted([p for p in preds if p["price"] and p["calibrated"] >= 0.5], key=lambda p: (-p["confidence"], -(p["edge"] or 0)))[:25],
        "perf": perf, "calibration": db.rows(con, "SELECT * FROM calibration"),
        "backtest": db.get_meta(con, "backtest"), "props_backtest": db.get_meta(con, "props_backtest"), "ladder": {"suggest": lad_s, "state": lad_c,
                                                            "survival": ladder.survival_table(p_ref)},
        "record": record,
        "props_record": props_record,
        "news_relevant": relevant_news(con, games),
        "results": results_map(con) if with_results else None,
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
