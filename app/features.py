"""Construcción de variables: historial, descanso, forma reciente e impacto de lesiones."""
import datetime as dt

import numpy as np
import pandas as pd

from . import config, db
from .teams import TZ

INJ_WEIGHT = {"out": 1.0, "doubtful": 0.75, "questionable": 0.4, "day-to-day": 0.3,
              "probable": 0.1, "suspension": 1.0}


def load_history(con, before: str) -> pd.DataFrame:
    """Partidos terminados antes de `before` (YYYY-MM-DD), una fila por partido."""
    g = pd.DataFrame(db.rows(con, """SELECT * FROM games WHERE status='post' AND date<?
                                      AND home_score IS NOT NULL ORDER BY date""", (before,)))
    if g.empty:
        return g
    tb = pd.DataFrame(db.rows(con, "SELECT game_id, team, poss FROM team_box"))
    if not tb.empty:
        hp = tb.rename(columns={"team": "home", "poss": "home_poss", "game_id": "id"})
        ap = tb.rename(columns={"team": "away", "poss": "away_poss", "game_id": "id"})
        g = g.merge(hp, on=["id", "home"], how="left").merge(ap, on=["id", "away"], how="left")
    else:
        g["home_poss"] = np.nan
        g["away_poss"] = np.nan
    g["margin"] = g["home_score"] - g["away_score"]
    g["total"] = g["home_score"] + g["away_score"]
    return g


def decay_weights(dates: pd.Series, ref: str, half_life=None) -> np.ndarray:
    hl = half_life or config.DECAY_HALF_LIFE_DAYS
    age = (pd.Timestamp(ref) - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy()
    return 0.5 ** (age / hl)


def team_log(hist: pd.DataFrame, team: str) -> pd.DataFrame:
    h = hist[hist.home == team].assign(m=lambda d: d.margin, pf=lambda d: d.home_score)
    a = hist[hist.away == team].assign(m=lambda d: -d.margin, pf=lambda d: d.away_score)
    return pd.concat([h, a]).sort_values("date")


def rest_days(hist: pd.DataFrame, team: str, date: str) -> int:
    tl = team_log(hist, team)
    if tl.empty:
        return 3
    last = pd.Timestamp(tl["date"].iloc[-1])
    return int(min((pd.Timestamp(date) - last).days - 1, 4))


def schedule_flags(hist: pd.DataFrame, team: str, date: str, venue: str) -> dict:
    """Descanso, 3 partidos en 4 noches y cambio de huso horario desde la sede anterior."""
    tl = team_log(hist, team)
    if tl.empty:
        return {"rest": 3, "b2b": 0, "g3in4": 0, "tz": 0}
    ts = pd.Timestamp(date)
    dts = pd.to_datetime(tl["date"])
    last = tl.iloc[-1]
    rest = int(min((ts - pd.Timestamp(last["date"])).days - 1, 4))
    n3 = int(((dts < ts) & (dts >= ts - pd.Timedelta(days=3))).sum())
    tz = 0
    if rest <= 2:
        tz = abs(TZ.get(venue, -6) - TZ.get(last["home"], -6))
    return {"rest": rest, "b2b": int(rest == 0), "g3in4": int(n3 >= 2), "tz": tz}


def form(hist: pd.DataFrame, team: str, n=10) -> float:
    tl = team_log(hist, team).tail(n)
    return float(tl["m"].mean()) if len(tl) else 0.0


def rotation(con, team: str, before: str, n_games=10) -> dict:
    """Jugadores regulares del equipo: jugaron al menos la mitad de los últimos 10 partidos con
    15+ minutos de promedio y aparecieron en alguno de los últimos 3 (los que llevan semanas fuera
    ya están reflejados en los ratings y no se cuentan otra vez)."""
    gids = [r["id"] for r in db.rows(con, """SELECT id FROM games WHERE status='post' AND date<?
                                             AND (home=? OR away=?) ORDER BY date DESC LIMIT ?""",
                                     (before, team, team, n_games))]
    if len(gids) < 5:
        return {}
    q = ",".join("?" * len(gids))
    pb = db.rows(con, f"""SELECT game_id, player, minutes, pts, reb, ast FROM player_box
                          WHERE team=? AND minutes>0 AND game_id IN ({q})""", (team, *gids))
    recent = {r["player"] for r in pb if r["game_id"] in gids[:3]}
    agg = {}
    for r in pb:
        a = agg.setdefault(r["player"], [0, 0.0, 0.0])
        a[0] += 1
        a[1] += r["minutes"]
        a[2] += r["pts"] + 0.7 * r["ast"] + 0.35 * r["reb"]
    return {p: {"mpg": m / gp, "vpg": v / gp} for p, (gp, m, v) in agg.items()
            if gp >= 0.5 * len(gids) and m / gp >= 15 and p in recent}


def player_values(con, team: str, before: str, n_games=10) -> dict:
    """Puntos de margen que pierde el equipo si falta cada regular (coeficiente calibrado con
    ausencias reales en el backtest)."""
    k = ctx_coefs(con)["abs"]
    return {p: k * v["vpg"] for p, v in rotation(con, team, before, n_games).items()}


CTX_DEFAULT = {"abs": 0.115, "g3": -0.5, "tz": -0.85}


def ctx_coefs(con) -> dict:
    c = dict(CTX_DEFAULT)
    c.update(db.get_meta(con, "ctx_coefs") or {})
    return c


def injury_impact(con, team: str, before: str) -> tuple[float, list]:
    vals = player_values(con, team, before)
    out = []
    total = 0.0
    for inj in db.rows(con, "SELECT player, status, detail FROM injuries WHERE team=?", (team,)):
        w = INJ_WEIGHT.get((inj["status"] or "").lower(), 0.3)
        v = vals.get(inj["player"], 0.0)
        if v > 0:
            total += w * v
            out.append({"player": inj["player"], "status": inj["status"], "impact": round(w * v, 2)})
    return total, sorted(out, key=lambda x: -x["impact"])


def rest_adjust(sh: dict, sa: dict, coefs: dict) -> float:
    """Ajuste al margen local por calendario: descanso (regla fija), 3 en 4 noches y huso horario."""
    base = (-1.6 if sh["rest"] == 0 else 0) - (-1.6 if sa["rest"] == 0 else 0) \
        + 0.3 * float(np.clip(sh["rest"] - sa["rest"], -2, 2))
    return base + coefs["g3"] * (sh["g3in4"] - sa["g3in4"]) + coefs["tz"] * (sh["tz"] - sa["tz"])


def game_context(con, hist, home, away, date):
    coefs = ctx_coefs(con)
    sh, sa = schedule_flags(hist, home, date, home), schedule_flags(hist, away, date, home)
    ih, inj_h = injury_impact(con, home, date)
    ia, inj_a = injury_impact(con, away, date)
    rest_adj = rest_adjust(sh, sa, coefs)
    n_h = len(team_log(hist, home)) if len(hist) else 0
    n_a = len(team_log(hist, away)) if len(hist) else 0
    return {
        "rest_home": sh["rest"], "rest_away": sa["rest"], "rest_adj": float(rest_adj),
        "g3in4_home": sh["g3in4"], "g3in4_away": sa["g3in4"], "tz_home": sh["tz"], "tz_away": sa["tz"],
        "inj_home": ih, "inj_away": ia, "inj_adj": float(ia - ih),
        "inj_list_home": inj_h, "inj_list_away": inj_a,
        "form_home": form(hist, home), "form_away": form(hist, away),
        "games_home": n_h, "games_away": n_a,
        "data_quality": float(min(1.0, min(n_h, n_a) / 20)),
    }


def today_str():
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo(config.TIMEZONE)).date().isoformat()
    except Exception:
        return dt.date.today().isoformat()
