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
                if m["key"] in ("h2h", "spreads", "totals"):   # primera línea vista (apertura)
                    con.execute("INSERT OR IGNORE INTO odds_open VALUES (?,?,?,?,?,?,?,?)",
                                (gid, bk["key"], m["key"], outcome, player, o.get("point"), o.get("price"), now))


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


def _reserve(con, per_day):
    """Créditos a guardar para lo que resta del mes (que no falten momios de partido)."""
    today = dt.date.today()
    nxt = (today.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return config.ODDS_MIN_REMAINING + (nxt - today).days * per_day


def _interest(con, gid, home, away):
    """Partidos más parejos primero: los titulares juegan minutos completos (sin paliza)."""
    best = {}
    for o in db.rows(con, "SELECT book, outcome, price FROM odds WHERE game_id=? AND market='h2h'", (gid,)):
        best.setdefault(o["book"], {})[o["outcome"]] = o["price"]
    from ..models.market_props import devig_pair
    ps = [devig_pair(b[home], b[away])[0] for b in best.values() if home in b and away in b]
    return abs(sum(ps) / len(ps) - 0.5) if ps else None


def collect_props(con, date: dt.date):
    """Props de jugadores (plan gratis: solo puntos). Se eligen hasta PROPS_MAX_GAMES partidos
    del día (los más parejos) y cada uno se consulta UNA vez, en las horas previas al inicio,
    cuando las líneas ya están publicadas y se conocen las bajas. 1 crédito por partido."""
    if not (config.ODDS_API_KEY and config.PROPS_ENABLED):
        return 0
    d = date.isoformat()
    games = db.rows(con, "SELECT id, home, away, start_time FROM games WHERE date=? AND status='pre'", (d,))
    pick = db.get_meta(con, f"props_pick:{d}")
    if pick is None:
        scored = [(s, g["id"]) for g in games
                  if db.get_meta(con, f"oddsev:{g['id']}") and (s := _interest(con, g["id"], g["home"], g["away"])) is not None]
        if not scored:
            return 0
        pick = [gid for _, gid in sorted(scored)[:config.PROPS_MAX_GAMES]]
        db.set_meta(con, f"props_pick:{d}", pick)
    cost = len(config.PROPS_MARKETS.split(",")) * (1 if config.ODDS_BOOKMAKERS else len(config.ODDS_REGIONS.split(",")))
    now_dt = dt.datetime.now(dt.timezone.utc)
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for g in games:
        if g["id"] not in pick or db.get_meta(con, f"props_done:{g['id']}"):
            continue
        try:
            st = dt.datetime.fromisoformat((g["start_time"] or "").replace("Z", "+00:00"))
        except ValueError:
            continue
        hours = (st - now_dt).total_seconds() / 3600
        if not (0 < hours <= config.PROPS_WINDOW_HOURS):
            continue
        if _remaining(con) - cost < _reserve(con, config.BASE_DAILY_CREDITS):
            log.info("Cuota reservada para los momios de partido: se omiten props")
            break
        evid = db.get_meta(con, f"oddsev:{g['id']}")
        r = requests.get(f"{BASE}/events/{evid}/odds", params=_params(config.PROPS_MARKETS), timeout=30)
        if r.status_code != 200:
            log.warning("props %s: %s", r.status_code, r.text[:150])
            continue
        db.set_meta(con, "odds_quota", {"remaining": r.headers.get("x-requests-remaining"),
                                        "used": r.headers.get("x-requests-used")})
        _store(con, g["id"], r.json(), now)
        db.set_meta(con, f"props_done:{g['id']}", now)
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
        if _remaining(con) - cost < _reserve(con, config.BASE_DAILY_CREDITS + config.PROPS_MAX_GAMES):
            log.info("Cuota reservada (momios de partido y props): se omiten líneas alternativas")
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
