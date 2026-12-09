"""Recolector de ESPN (endpoints públicos JSON): calendario, resultados, box scores,
alineaciones titulares, lesiones y noticias."""
import datetime as dt
import logging
import time

import requests

from .. import config, db
from ..teams import TEAMS, canon

NBA_TEAMS = set(TEAMS.values())
VALID_SEASON_TYPES = {2, 3, 5}  # temporada regular, playoffs, play-in (sin pretemporada ni All-Star)

log = logging.getLogger("espn")
BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HEAD = {"User-Agent": "Mozilla/5.0 (nba-predictor)"}


def _get(path, **params):
    for attempt in range(3):
        try:
            r = requests.get(f"{BASE}/{path}", params=params, headers=HEAD, timeout=20)
            if r.status_code == 200:
                time.sleep(config.HTTP_DELAY_SEC)
                return r.json()
            log.warning("ESPN %s -> %s", path, r.status_code)
        except requests.RequestException as e:
            log.warning("ESPN error %s: %s", path, e)
        time.sleep(2 * (attempt + 1))
    return None


def _int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- calendario
def collect_scoreboard(con, date: dt.date):
    data = _get("scoreboard", dates=date.strftime("%Y%m%d"), limit=50)
    if not data:
        return 0
    n = 0
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        stype = ev.get("season", {}).get("type")
        if stype is not None and int(stype) not in VALID_SEASON_TYPES:
            continue
        if canon(teams["home"]["team"]["displayName"]) not in NBA_TEAMS or \
                canon(teams["away"]["team"]["displayName"]) not in NBA_TEAMS:
            continue
        state = ev.get("status", {}).get("type", {}).get("state", "pre")
        h, a = teams["home"], teams["away"]
        old = con.execute("SELECT boxed FROM games WHERE id=?", (ev["id"],)).fetchone()
        db.upsert(con, "games", {
            "id": ev["id"], "date": date.isoformat(), "start_time": ev.get("date"),
            "season": ev.get("season", {}).get("year"),
            "home": canon(h["team"]["displayName"]), "away": canon(a["team"]["displayName"]),
            "home_abbr": h["team"].get("abbreviation"), "away_abbr": a["team"].get("abbreviation"),
            "home_score": _int(h.get("score")) if state != "pre" else None,
            "away_score": _int(a.get("score")) if state != "pre" else None,
            "status": state, "boxed": old["boxed"] if old else 0,
        })
        n += 1
    return n


# ---------------------------------------------------------------- box score
def _split(v):
    try:
        a, b = str(v).split("-")
        return int(a), int(b)
    except ValueError:
        return None, None


def _team_stats(stat_list):
    s = {x.get("name"): x.get("displayValue") for x in stat_list}
    fgm, fga = _split(s.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
    f3m, f3a = _split(s.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
    ftm, fta = _split(s.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
    return {
        "fgm": fgm, "fga": fga, "fg3m": f3m, "fg3a": f3a, "ftm": ftm, "fta": fta,
        "oreb": _int(s.get("offensiveRebounds")), "dreb": _int(s.get("defensiveRebounds")),
        "tov": _int(s.get("totalTurnovers") or s.get("turnovers")), "ast": _int(s.get("assists")),
    }


def possessions(t):
    try:
        return t["fga"] - t["oreb"] + t["tov"] + 0.44 * t["fta"]
    except TypeError:
        return None


def collect_summary(con, game_id):
    data = _get("summary", event=game_id)
    if not data:
        return False
    g = con.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
    box = data.get("boxscore", {})
    scores = {canon(c["team"]["displayName"]): _int(c.get("score"))
              for c in data.get("header", {}).get("competitions", [{}])[0].get("competitors", [])}
    tnames = []
    for t in box.get("teams", []):
        name = canon(t["team"]["displayName"])
        tnames.append(name)
        st = _team_stats(t.get("statistics", []))
        st.update(game_id=game_id, team=name, pts=scores.get(name),
                  is_home=int(g is not None and name == g["home"]))
        st["poss"] = possessions(st)
        st["opp"] = None
        db.upsert(con, "team_box", st)
    if len(tnames) == 2:
        for i in (0, 1):
            con.execute("UPDATE team_box SET opp=? WHERE game_id=? AND team=?",
                        (tnames[1 - i], game_id, tnames[i]))
    for block in box.get("players", []):
        team = canon(block["team"]["displayName"])
        for sgrp in block.get("statistics", []):
            keys = sgrp.get("keys") or [k.lower() for k in sgrp.get("labels", [])]
            for ath in sgrp.get("athletes", []):
                stats = dict(zip(keys, ath.get("stats", [])))
                if not stats or ath.get("didNotPlay"):
                    continue
                f3 = stats.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted") or stats.get("3pt", "0-0")
                db.upsert(con, "player_box", {
                    "game_id": game_id, "player_id": ath["athlete"]["id"],
                    "player": ath["athlete"]["displayName"], "team": team,
                    "starter": int(bool(ath.get("starter"))),
                    "minutes": float(_int(stats.get("minutes") or stats.get("min")) or 0),
                    "pts": _int(stats.get("points") or stats.get("pts")) or 0,
                    "reb": _int(stats.get("rebounds") or stats.get("reb")) or 0,
                    "ast": _int(stats.get("assists") or stats.get("ast")) or 0,
                    "fg3m": _split(f3)[0] or 0,
                })
    # alineaciones previas al partido (ESPN las publica en 'rosters' cuando existen)
    now = dt.datetime.utcnow().isoformat()
    for r in data.get("rosters", []):
        team = canon(r.get("team", {}).get("displayName", ""))
        for p in r.get("roster", []):
            if p.get("starter"):
                db.upsert(con, "lineups", {"game_id": game_id, "team": team,
                                           "player": p["athlete"]["displayName"],
                                           "starter": 1, "updated": now})
    if g and g["status"] == "post":
        con.execute("UPDATE games SET boxed=1 WHERE id=?", (game_id,))
    return True


# ---------------------------------------------------------------- lesiones / noticias
def collect_injuries(con):
    data = _get("injuries")
    if not data:
        return 0
    con.execute("DELETE FROM injuries")
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for team in data.get("injuries", []):
        tname = canon(team.get("displayName", ""))
        for inj in team.get("injuries", []):
            db.upsert(con, "injuries", {
                "team": tname, "player": inj.get("athlete", {}).get("displayName", "?"),
                "status": inj.get("status", ""),
                "detail": inj.get("shortComment") or inj.get("longComment") or "",
                "updated": inj.get("date") or now})
            n += 1
    return n


def collect_news(con, limit=50):
    data = _get("news", limit=limit)
    if not data:
        return 0
    for a in data.get("articles", []):
        teams = [c.get("description") for c in a.get("categories", []) if c.get("type") == "team"]
        db.upsert(con, "news", {
            "id": str(a.get("id") or a.get("headline")), "published": a.get("published"),
            "headline": a.get("headline"), "description": a.get("description"),
            "link": a.get("links", {}).get("web", {}).get("href"),
            "teams": ", ".join(canon(t) for t in teams if t)})
    return len(data.get("articles", []))


# ---------------------------------------------------------------- tareas compuestas
def refresh_window(con, days_back=2, days_fwd=1):
    today = dt.date.today()
    for d in range(-days_back, days_fwd + 1):
        collect_scoreboard(con, today + dt.timedelta(days=d))
    pending = db.rows(con, "SELECT id FROM games WHERE status='post' AND boxed=0")
    for g in pending:
        collect_summary(con, g["id"])
    # alineaciones del día (si ya se publicaron)
    for g in db.rows(con, "SELECT id FROM games WHERE date=? AND status='pre'", (today.isoformat(),)):
        collect_summary(con, g["id"])


def backfill(con, start: dt.date, end: dt.date):
    """Descarga histórico día por día (útil para calibrar). ~1 temporada ≈ 20-30 min."""
    d = start
    while d <= end:
        if collect_scoreboard(con, d):
            con.commit()
            for g in db.rows(con, "SELECT id FROM games WHERE date=? AND status='post' AND boxed=0",
                             (d.isoformat(),)):
                collect_summary(con, g["id"])
            con.commit()
            log.info("backfill %s ok", d)
        d += dt.timedelta(days=1)
