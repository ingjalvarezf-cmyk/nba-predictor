"""Construcción de variables: historial, descanso, forma reciente e impacto de lesiones."""
import datetime as dt

import numpy as np
import pandas as pd

from . import config, db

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


def form(hist: pd.DataFrame, team: str, n=10) -> float:
    tl = team_log(hist, team).tail(n)
    return float(tl["m"].mean()) if len(tl) else 0.0


def player_values(con, team: str, before: str, n_games=15) -> dict:
    """Valor aproximado de cada jugador en puntos de margen (heurístico calibrable)."""
    pb = db.rows(con, """SELECT pb.player, pb.minutes, pb.pts, pb.reb, pb.ast FROM player_box pb
                          JOIN games g ON g.id=pb.game_id
                          WHERE pb.team=? AND g.date<? ORDER BY g.date DESC LIMIT ?""",
                 (team, before, n_games * 14))
    if not pb:
        return {}
    df = pd.DataFrame(pb)
    agg = df.groupby("player").agg(min=("minutes", "mean"), pts=("pts", "mean"),
                                   reb=("reb", "mean"), ast=("ast", "mean"), gp=("pts", "size"))
    # producción por encima de un reemplazo (~60 % de su producción en esos minutos)
    prod = agg.pts + 0.7 * agg.ast + 0.35 * agg.reb
    val = 0.4 * prod * (agg["min"] / 36).clip(upper=1.1) * 0.55
    return val.to_dict()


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


def game_context(con, hist, home, away, date):
    rh, ra = rest_days(hist, home, date), rest_days(hist, away, date)
    ih, inj_h = injury_impact(con, home, date)
    ia, inj_a = injury_impact(con, away, date)
    rest_adj = (-1.6 if rh == 0 else 0) - (-1.6 if ra == 0 else 0) + 0.3 * np.clip(rh - ra, -2, 2)
    n_h = len(team_log(hist, home)) if len(hist) else 0
    n_a = len(team_log(hist, away)) if len(hist) else 0
    return {
        "rest_home": rh, "rest_away": ra, "rest_adj": float(rest_adj),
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
