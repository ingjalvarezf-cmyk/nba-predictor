"""Recolector de momios de The Odds API (formato decimal).
Mercados: h2h (ganador), spreads (hándicap), totals (altas/bajas) y props de jugadores.
Costo por llamada = nº mercados × nº regiones (plan gratuito: 500 créditos/mes)."""
import datetime as dt
import logging

import requests

from .. import config, db
from ..teams import canon

log = logging.getLogger("odds")
BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"


def _params(markets):
    p = {"apiKey": config.ODDS_API_KEY, "regions": config.ODDS_REGIONS,
         "markets": markets, "oddsFormat": "decimal", "dateFormat": "iso"}
    if config.ODDS_BOOKMAKERS:
        p["bookmakers"] = config.ODDS_BOOKMAKERS
        p.pop("regions")
    return p


def _parse_time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def match_game(con, home, away, commence):
    cands = db.rows(con, "SELECT id, start_time FROM games WHERE home=? AND away=? "
                         "ORDER BY date DESC LIMIT 5", (home, away))
    ct = _parse_time(commence)
    for c in cands:
        st = _parse_time(c["start_time"])
        if st and ct and abs((st - ct).total_seconds()) < 18 * 3600:
            return c["id"]
    return None


def _store(con, gid, ev, now):
    for bk in ev.get("bookmakers", []):
        for m in bk.get("markets", []):
            for o in m.get("outcomes", []):
                is_prop = m["key"].startswith("player_")
                is_alt = m["key"].startswith("alternate_")
                outcome = o["name"] if (is_prop or "totals" in m["key"]) else canon(o["name"])
                # en líneas alternativas hay varias líneas por equipo: la línea va en 'player' para la clave única
                player = o.get("description", "") if is_prop else (f"alt:{o.get('point')}" if is_alt else "")
                db.upsert(con, "odds", {
                    "game_id": gid, "book": bk["key"], "market": m["key"],
                    "outcome": outcome, "player": player,
                    "point": o.get("point"), "price": o.get("price"), "updated": now})


def collect_odds(con):
    if not config.ODDS_API_KEY:
        log.info("Sin ODDS_API_KEY: se omiten momios")
        return 0
    r = requests.get(f"{BASE}/odds", params=_params("h2h,spreads,totals"), timeout=30)
    if r.status_code != 200:
        log.warning("Odds API %s: %s", r.status_code, r.text[:200])
        return 0
    db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"),
                                    "used": r.headers.get("x-requests-used")})
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for ev in r.json():
        gid = match_game(con, canon(ev["home_team"]), canon(ev["away_team"]), ev["commence_time"])
        if not gid:
            continue
        db.set_meta(con, f"oddsev:{gid}", ev["id"])
        _store(con, gid, ev, now)
        n += 1
    return n


def collect_props(con, date: dt.date):
    """Props por partido (1 llamada por partido; cuidado con la cuota)."""
    if not (config.ODDS_API_KEY and config.PROPS_ENABLED):
        return 0
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for g in db.rows(con, "SELECT id FROM games WHERE date=? AND status='pre'", (date.isoformat(),)):
        evid = db.get_meta(con, f"oddsev:{g['id']}")
        if not evid:
            continue
        r = requests.get(f"{BASE}/events/{evid}/odds", params=_params(config.PROPS_MARKETS), timeout=30)
        if r.status_code == 200:
            _store(con, g["id"], r.json(), now)
            n += 1
    return n


def _remaining(con):
    q = db.get_meta(con, "odds_quota") or {}
    try:
        return int(q.get("remaining"))
    except (TypeError, ValueError):
        return 10 ** 6


def collect_alt_lines(con, date: dt.date):
    """Líneas alternativas solo para los partidos con favorito más claro (cuida la cuota).
    Se consulta una vez por partido."""
    if not (config.ODDS_API_KEY and config.ALT_LINES_ENABLED):
        return 0
    from ..models.market_props import devig_pair
    cands = []
    for g in db.rows(con, "SELECT id, home, away FROM games WHERE date=? AND status='pre'", (date.isoformat(),)):
        if db.get_meta(con, f"alt_done:{g['id']}") or not db.get_meta(con, f"oddsev:{g['id']}"):
            continue
        best = {}
        for o in db.rows(con, "SELECT book, outcome, price FROM odds WHERE game_id=? AND market='h2h'", (g["id"],)):
            best.setdefault(o["book"], {})[o["outcome"]] = o["price"]
        probs = [devig_pair(b[g["home"]], b[g["away"]])[0] for b in best.values() if g["home"] in b and g["away"] in b]
        if probs:
            ph = sum(probs) / len(probs)
            fav = max(ph, 1 - ph)
            if fav >= config.ALT_MIN_FAV_PROB:
                cands.append((fav, g["id"]))
    n = 0
    cost = len(config.ALT_MARKETS.split(",")) * (1 if config.ODDS_BOOKMAKERS else len(config.ODDS_REGIONS.split(",")))
    now = dt.datetime.utcnow().isoformat()
    for fav, gid in sorted(cands, reverse=True)[:config.ALT_MAX_GAMES]:
        if _remaining(con) - cost < config.ODDS_MIN_REMAINING:
            log.info("Cuota baja: se omiten líneas alternativas")
            break
        evid = db.get_meta(con, f"oddsev:{gid}")
        r = requests.get(f"{BASE}/events/{evid}/odds", params=_params(config.ALT_MARKETS), timeout=30)
        if r.status_code != 200:
            log.warning("alt %s: %s", r.status_code, r.text[:150])
            continue
        db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"),
                                        "used": r.headers.get("x-requests-used")})
        _store(con, gid, r.json(), now)
        db.set_meta(con, f"alt_done:{gid}", now)
        n += 1
    return n
