"""Modelo de props de jugadores (puntos; sirve también para rebotes, asistencias y triples).

Proyección = producción por minuto (memoria larga) x minutos esperados, ajustada por:
  - defensa del rival (puntos permitidos por posesión frente a la liga, últimos 15 partidos),
  - minutos que dejan libres los compañeros regulares que no juegan (lesiones),
  - un factor de encogimiento aprendido.
La dispersión crece con la proyección: sd = a + b*sqrt(media). Todos los coeficientes se
aprenden con un backtest walk-forward sobre los box scores (props_model.fit), sin gastar
créditos: se compara contra una línea sintética tipo casa (promedio reciente + 0.5).
"""
import datetime as dt
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from .. import db
from .stat_models import phi

RATE_DECAY, RATE_N = 0.95, 40      # memoria larga para la producción por minuto
MIN_DECAY, MIN_N = 0.85, 8         # minutos: últimos 8 partidos
DEFAULT = {"def": 0.45, "mins_up": 0.35, "one": -0.065, "sd_a": 1.4, "sd_b": 1.39, "cal_a": 0.8, "cal_b": 0.0}
STATS = ("pts", "reb", "ast", "fg3m")


def norm_name(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", " ", s)
    return " ".join(w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def coefs(con, stat="pts"):
    c = dict(DEFAULT)
    c.update((db.get_meta(con, "props_coefs") or {}).get(stat, {}))
    return c


def _base(v, m):
    """v, m: producción y minutos del más reciente al más antiguo."""
    v, m = np.asarray(v, float)[:RATE_N], np.asarray(m, float)[:RATE_N]
    w = RATE_DECAY ** np.arange(len(v))
    rate = float(np.sum(v * w) / np.sum(m * w))
    mm = m[:MIN_N]
    wm = MIN_DECAY ** np.arange(len(mm))
    mins = float(np.sum(mm * wm) / np.sum(wm))
    avg = float(np.average(v[:15], weights=0.88 ** np.arange(len(v[:15]))))
    return rate * mins, mins, avg


def _sd(mean, c):
    return max(2.0, c["sd_a"] + c["sd_b"] * math.sqrt(max(mean, 0.5)))


def opp_defense(con, opp, before):
    """Puntos por posesión que permite el rival (últimos 15) entre el promedio de la liga (30 días)."""
    rows = db.rows(con, """SELECT t2.pts op, t1.poss poss FROM team_box t1
                           JOIN team_box t2 ON t2.game_id=t1.game_id AND t2.team<>t1.team
                           JOIN games g ON g.id=t1.game_id
                           WHERE t1.team=? AND g.date<? AND t1.poss>0 ORDER BY g.date DESC LIMIT 15""", (opp, before))
    start = (dt.date.fromisoformat(before) - dt.timedelta(days=30)).isoformat()
    lg = con.execute("""SELECT AVG(tb.pts*1.0/tb.poss) FROM team_box tb JOIN games g ON g.id=tb.game_id
                        WHERE g.date<? AND g.date>=? AND tb.poss>0""", (before, start)).fetchone()[0]
    if len(rows) < 5 or not lg:
        return 1.0
    return float(np.mean([r["op"] / r["poss"] for r in rows]) / lg)


def project(con, player, team, opp, before, stat="pts", abs_minutes=0.0):
    rows = db.rows(con, f"""SELECT pb.{stat} v, pb.minutes m FROM player_box pb JOIN games g ON g.id=pb.game_id
                            WHERE pb.player=? AND g.date<? AND pb.minutes>0 ORDER BY g.date DESC LIMIT ?""",
                   (player, before, RATE_N))
    if len(rows) < 5:
        return None
    c = coefs(con, stat)
    base, mins, avg = _base([r["v"] for r in rows], [r["m"] for r in rows])
    dfac = opp_defense(con, opp, before) if stat == "pts" else 1.0
    mean = base * (1 + c["one"] + c["def"] * (dfac - 1)) + c["mins_up"] * abs_minutes * mins / 240 * (base / max(mins, 1))
    mean = max(mean, 0.0)
    return {"mean": float(mean), "sd": _sd(mean, c), "n": len(rows), "mins": mins, "avg": avg,
            "def_factor": round(dfac, 3)}


def p_over(proj, line, stat="pts", cal=None):
    """Prob. de superar la línea; con `cal` = (a, b) se aplica la calibración del backtest."""
    if proj is None:
        return None
    if stat in ("fg3m", "ast") and proj["mean"] < 8:   # conteos bajos: Poisson
        lam = max(proj["mean"], 0.05)
        k = math.floor(line)
        p = 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))
    else:
        p = 1 - phi((line - proj["mean"]) / proj["sd"])
    if cal:
        p = min(max(p, 1e-4), 1 - 1e-4)
        p = 1 / (1 + math.exp(-(cal[0] * math.log(p / (1 - p)) + cal[1])))
    return p


# ------------------------------------------------------------------ backtest y ajuste
def _dataset(con, stat="pts"):
    G = pd.DataFrame(db.rows(con, """SELECT id, date, home, away FROM games WHERE status='post'
                                     AND home_score IS NOT NULL ORDER BY date"""))
    PB = pd.DataFrame(db.rows(con, f"""SELECT pb.game_id, pb.player, pb.team, pb.minutes, pb.{stat} v, g.date, g.home, g.away
                                       FROM player_box pb JOIN games g ON g.id=pb.game_id ORDER BY g.date"""))
    TB = pd.DataFrame(db.rows(con, """SELECT tb.game_id, tb.team, tb.pts, tb.poss, g.date FROM team_box tb
                                      JOIN games g ON g.id=tb.game_id WHERE tb.poss>0 ORDER BY g.date"""))
    if G.empty or PB.empty or TB.empty:
        return pd.DataFrame()
    opp_pts = TB.merge(TB[["game_id", "team", "pts"]], on="game_id", suffixes=("", "_o"))
    opp_pts = opp_pts[opp_pts.team != opp_pts.team_o]
    opp_pts["allowed"] = opp_pts.pts_o / opp_pts.poss
    tdef = {}
    for t, s in opp_pts.sort_values("date").groupby("team"):
        a = s.allowed.to_numpy()
        for i, gid in enumerate(s.game_id):
            tdef[(gid, t)] = float(a[max(0, i - 15):i].mean()) if i >= 5 else np.nan
    TB["ppp"] = TB.pts / TB.poss
    daily = TB.groupby("date").ppp.mean()
    lg = daily.rolling(30, min_periods=5).mean().shift(1).to_dict()
    # minutos de regulares ausentes por equipo y partido
    P = PB[PB.minutes > 0]
    sched = pd.concat([G[["id", "date", "home"]].rename(columns={"home": "team"}),
                       G[["id", "date", "away"]].rename(columns={"away": "team"})]).sort_values("date")
    absm = {}
    for t, s in sched.groupby("team"):
        ids = s.id.tolist()
        Pt = P[P.team == t]
        by_game = {g: d for g, d in Pt.groupby("game_id")}
        for i, gid in enumerate(ids):
            if i < 5:
                absm[(gid, t)] = 0.0
                continue
            last = ids[max(0, i - 10):i]
            L = pd.concat([by_game[g] for g in last if g in by_game]) if any(g in by_game for g in last) else None
            if L is None:
                absm[(gid, t)] = 0.0
                continue
            agg = L.groupby("player").minutes.agg(["size", "mean"])
            rec = set(pd.concat([by_game[g] for g in ids[max(0, i - 3):i] if g in by_game]).player) \
                if any(g in by_game for g in ids[max(0, i - 3):i]) else set()
            reg = agg[(agg["size"] >= 0.5 * len(last)) & (agg["mean"] >= 15) & agg.index.isin(rec)]
            played = set(by_game[gid].player[by_game[gid].minutes > 0]) if gid in by_game else set()
            absm[(gid, t)] = float(reg[~reg.index.isin(played)]["mean"].sum())
    recs = []
    for pl, s in P.groupby("player"):
        v, m = s.v.to_numpy(float), s.minutes.to_numpy(float)
        for i in range(5, len(s)):
            r = s.iloc[i]
            vv, mm = v[max(0, i - RATE_N):i][::-1], m[max(0, i - RATE_N):i][::-1]
            base, mins, avg = _base(vv, mm)
            w15 = 0.88 ** np.arange(min(15, len(vv)))
            old = float(np.sum(vv[:15] * w15) / np.sum(mm[:15] * w15) * np.sum(mm[:5] * w15[:5]) / np.sum(w15[:5]))
            opp = r.away if r.team == r.home else r.home
            od, l = tdef.get((r.game_id, opp), np.nan), lg.get(r.date, np.nan)
            recs.append((r.date, v[i], base, old, mins, avg, (od / l) if l and not np.isnan(od) else np.nan,
                         absm.get((r.game_id, r.team), 0.0)))
    return pd.DataFrame(recs, columns=["date", "y", "base", "old", "mins", "avg", "dfac", "absm"]).dropna()


def _design(D, stat):
    b = D.base.to_numpy()
    return np.c_[b * (D.dfac - 1) if stat == "pts" else np.zeros(len(D)),
                 D.absm * D.mins / 240 * (b / D.mins.clip(lower=1)), b]


def _solve(X, r):
    return np.linalg.solve(X.T @ X + 10 * np.eye(X.shape[1]), X.T @ r)


def _sdfit(y, pred):
    A = np.c_[np.ones(len(pred)), np.sqrt(np.maximum(pred, 0.5))]
    return np.linalg.lstsq(A, np.abs(y - pred) * math.sqrt(math.pi / 2), rcond=None)[0]


def fit(con, stat="pts", min_rows=3000):
    """Backtest con origen móvil (cada mes se predice solo con lo aprendido en meses anteriores),
    mide la mejora contra la proyección simple anterior y aprende coeficientes y calibración."""
    D = _dataset(con, stat)
    if len(D) < min_rows:
        return {"error": f"pocos datos ({len(D)})"}
    D = D.sort_values("date").reset_index(drop=True)
    D["mo"] = D.date.str[:7]
    X, b, y = _design(D, stat), D.base.to_numpy(), D.y.to_numpy(float)
    line = (np.floor(D.avg) + 0.5).to_numpy()
    over = (y > line).astype(float)
    pred, prob, test = np.full(len(D), np.nan), np.full(len(D), np.nan), np.zeros(len(D), bool)
    for m in sorted(D.mo.unique())[3:]:
        tr, te = (D.mo < m).to_numpy(), (D.mo == m).to_numpy()
        w = _solve(X[tr], (y - b)[tr])
        pt = b + X @ w
        sa, sb = _sdfit(y[tr], pt[tr])
        sd = np.maximum(2.0, sa + sb * np.sqrt(np.maximum(pt, 0.5)))
        pred[te] = pt[te]
        prob[te] = 1 - 0.5 * (1 + np.vectorize(math.erf)((line[te] - pt[te]) / sd[te] / math.sqrt(2)))
        test |= te
    if test.sum() < 500:
        return {"error": "historial insuficiente para el backtest"}
    p = np.clip(prob[test], 1e-4, 1 - 1e-4)
    o = over[test]
    # solo la pendiente (sobreconfianza); el sesgo de la línea sintética no se traslada a las casas
    L = np.log(p / (1 - p))
    ca = min(np.arange(0.5, 1.21, 0.02), key=lambda a: float(np.mean((1 / (1 + np.exp(-a * L)) - o) ** 2)))
    cb = 0.0
    pc = 1 / (1 + np.exp(-ca * L))
    rel = []
    pf, hit = np.where(pc >= 0.5, pc, 1 - pc), np.where(pc >= 0.5, o, 1 - o)
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.0)):
        k = (pf >= lo) & (pf < hi)
        if k.sum() >= 30:
            rel.append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "n": int(k.sum()),
                        "predicted": round(float(pf[k].mean()), 3), "observed": round(float(hit[k].mean()), 3)})
    summary = {"stat": stat, "n": int(len(D)), "n_test": int(test.sum()), "from": D.date.iloc[0], "to": D.date.iloc[-1],
               "mae_old": round(float(np.mean(np.abs(y - D.old.to_numpy())[test])), 3),
               "mae_model": round(float(np.mean(np.abs(y - pred)[test])), 3),
               "brier_raw": round(float(np.mean((p - o) ** 2)), 4),
               "brier_cal": round(float(np.mean((pc - o) ** 2)), 4), "reliability": rel}
    w = _solve(X, y - b)                 # coeficientes finales con todo el historial
    pt = b + X @ w
    sa, sb = _sdfit(y, pt)
    c = {"def": float(np.clip(w[0], 0, 1.2)), "mins_up": float(np.clip(w[1], 0, 0.8)),
         "one": float(np.clip(w[2], -0.2, 0.1)), "sd_a": float(sa), "sd_b": float(sb),
         "cal_a": float(ca), "cal_b": float(cb)}
    allc = db.get_meta(con, "props_coefs") or {}
    allc[stat] = {k: round(v, 4) for k, v in c.items()}
    db.set_meta(con, "props_coefs", allc)
    summary["coefs"] = allc[stat]
    bt = db.get_meta(con, "props_backtest") or {}
    bt[stat] = summary
    db.set_meta(con, "props_backtest", bt)
    return summary
