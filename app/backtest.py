"""Validación walk-forward: para cada fecha se ajustan los modelos SOLO con partidos previos,
se predice y se compara con el resultado. Aprende pesos (Brier), la pendiente del modelo
difuso y la calibración del consenso; también produce la curva de confiabilidad."""
import datetime as dt

import numpy as np
import pandas as pd

from . import consensus, db, features
from .models.fuzzy import FuzzyGameModel
from .models.stat_models import Efficiency, Elo, RidgeOD


def _absences(con, team, d, gid, cache):
    """Valor (sin escalar) de los regulares que no jugaron ese partido: ausencias reales."""
    key = (team, d)
    if key not in cache:
        cache[key] = features.rotation(con, team, d)
    played = {r["player"] for r in db.rows(con, "SELECT player FROM player_box WHERE game_id=? AND team=? AND minutes>0",
                                           (gid, team))}
    if not played:          # sin box score: no se sabe quién faltó
        return 0.0
    return float(sum(v["vpg"] for p, v in cache[key].items() if p not in played))


def _walk(con, hist_all, dates, warmup, refit_every, half_life=None):
    """Predicciones walk-forward sin ajustes de contexto (se agregan después con coeficientes
    aprendidos). Devuelve una fila por partido con márgenes, totales y variables de contexto."""
    from . import config
    keep = config.DECAY_HALF_LIFE_DAYS
    if half_life:
        config.DECAY_HALF_LIFE_DAYS = half_life
    recs, models, last_fit, cache = [], None, None, {}
    try:
        for d in dates:
            hist = hist_all[hist_all.date < d]
            if len(hist) < warmup:
                continue
            if models is None or (pd.Timestamp(d) - pd.Timestamp(last_fit)).days >= refit_every:
                models = (Elo().fit(hist), RidgeOD().fit(hist, d), Efficiency().fit(hist, d))
                last_fit = d
            elo, rid, eff = models
            for g in hist_all[hist_all.date == d].itertuples():
                dr, de, dl = rid.predict(g.home, g.away, 0.0), eff.predict(g.home, g.away, 0.0), \
                    elo.predict(g.home, g.away, 0.0)
                sh = features.schedule_flags(hist, g.home, d, g.home)
                sa = features.schedule_flags(hist, g.away, d, g.home)
                recs.append({"date": d, "y": float(g.margin > 0), "margin": g.margin, "total": g.total,
                             "m_elo": dl.margin, "s_elo": dl.sd_m, "m_ratings": dr.margin, "s_ratings": dr.sd_m,
                             "m_eff": de.margin if de else np.nan, "s_eff": de.sd_m if de else np.nan,
                             "t_ratings": dr.total, "t_eff": de.total if de else np.nan,
                             "fd": features.form(hist, g.home) - features.form(hist, g.away),
                             "rh": sh["rest"], "ra": sa["rest"],
                             "rest0": features.rest_adjust(sh, sa, {"g3": 0, "tz": 0}),
                             "g3": sh["g3in4"] - sa["g3in4"], "tz": sh["tz"] - sa["tz"],
                             "absd": (_absences(con, g.away, d, g.id, cache) - _absences(con, g.home, d, g.id, cache))
                             if warmup is not None else 0.0})
    finally:
        config.DECAY_HALF_LIFE_DAYS = keep
    return pd.DataFrame(recs)


def fit_ctx(df):
    """Coeficientes de contexto por ridge sin intercepto sobre el residuo del margen
    (después de la regla fija de descanso). Se acotan a rangos razonables."""
    base = df[["m_ratings", "m_eff"]].mean(axis=1) + df.rest0
    r = (df.margin - base).to_numpy()
    X = np.c_[df.absd, df.g3, df.tz]
    w = np.linalg.solve(X.T @ X + 50 * np.eye(3), X.T @ r)
    return {"abs": float(np.clip(w[0], 0.0, 0.25)), "g3": float(np.clip(w[1], -2.0, 0.0)),
            "tz": float(np.clip(w[2], -1.5, 0.0))}


def tune_half_life(con, hist_all, candidates=(45, 70, 100), days=240):
    """Vida media de los ratings: se elige la que da menor Brier en los últimos `days` días."""
    end = hist_all.date.max()
    start = (pd.Timestamp(end) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    dates = [d for d in sorted(hist_all.date.unique()) if d >= start]
    res = {}
    for hl in candidates:
        df = _walk(con, hist_all, dates, 150, 14, hl)
        if df.empty:
            continue
        m = df[["m_ratings", "m_eff"]].mean(axis=1) + df.rest0
        p = _phi(m / df.s_ratings)
        res[hl] = round(float(np.mean((p - df.y) ** 2)), 5)
    if res:
        best = min(res, key=res.get)
        db.set_meta(con, "decay_half_life", best)
        db.set_meta(con, "half_life_scores", res)
        return best, res
    return None, res


def run(con, start=None, end=None, refit_every=7, warmup=150, tune=None):
    from . import config
    hist_all = features.load_history(con, "9999-12-31")
    if len(hist_all) < warmup + 50:
        return {"error": f"Se necesitan al menos {warmup + 50} partidos terminados (hay {len(hist_all)})."}
    # la vida media se re-evalúa una vez por semana (o si se pide)
    last = db.get_meta(con, "half_life_tuned")
    if tune or (tune is None and (not last or (dt.date.today() - dt.date.fromisoformat(last)).days >= 7)):
        tune_half_life(con, hist_all)
        db.set_meta(con, "half_life_tuned", dt.date.today().isoformat())
    hl = db.get_meta(con, "decay_half_life") or config.DECAY_HALF_LIFE_DAYS
    dates = sorted(hist_all.date.unique())
    dates = [d for d in dates if (start is None or d >= start) and (end is None or d <= end)]
    df = _walk(con, hist_all, dates, warmup, refit_every, hl)
    if df.empty:
        return {"error": "Sin datos para evaluar"}
    coefs = fit_ctx(df)
    db.set_meta(con, "ctx_coefs", coefs)
    df["adj"] = df.rest0 + coefs["g3"] * df.g3 + coefs["tz"] * df.tz + coefs["abs"] * df.absd
    for m, s in (("elo", "s_elo"), ("ratings", "s_ratings"), ("efficiency", "s_eff")):
        col = {"elo": "m_elo", "ratings": "m_ratings", "efficiency": "m_eff"}[m]
        df[col] = df[col] + df.adj
        df[m] = _phi(df[col] / df[s])
    fz = FuzzyGameModel()
    advs = []
    for r in df.itertuples():
        base = np.nanmean([r.m_ratings - r.adj, r.m_eff - r.adj])
        advs.append(fz.predict(base, r.fd, r.rh - r.ra, coefs["abs"] * r.absd)[1])
    df["adv"] = advs
    if df.empty:
        return {"error": "Sin datos para evaluar"}
    # pendiente óptima del modelo difuso (búsqueda en malla por log-loss)
    best_k, best_ll = 2.6, 9
    for k in np.arange(1.0, 6.01, 0.1):
        p = np.clip(1 / (1 + np.exp(-k * df.adv)), 1e-4, 1 - 1e-4)
        ll = -np.mean(df.y * np.log(p) + (1 - df.y) * np.log(1 - p))
        if ll < best_ll:
            best_k, best_ll = float(k), ll
    df["fuzzy"] = 1 / (1 + np.exp(-best_k * df.adv))
    db.set_meta(con, "fuzzy_k", round(best_k, 2))

    now = dt.datetime.utcnow().isoformat()
    out = {"n": len(df), "from": df.date.min(), "to": df.date.max(), "models": {}}
    for m in ("elo", "ratings", "efficiency", "fuzzy"):
        s = df.dropna(subset=[m])
        p = np.clip(s[m], 1e-4, 1 - 1e-4)
        brier = float(np.mean((p - s.y) ** 2))
        ll = float(-np.mean(s.y * np.log(p) + (1 - s.y) * np.log(1 - p)))
        acc = float(np.mean((p > 0.5) == (s.y == 1)))
        out["models"][m] = {"brier": round(brier, 4), "logloss": round(ll, 4), "accuracy": round(acc, 4)}
        db.upsert(con, "model_perf", {"model": m, "market": "h2h", "n": len(s), "brier": brier,
                                      "logloss": ll, "weight": None, "updated": now})
    # consenso sin mercado, con los pesos recién aprendidos
    w = consensus.weights(con, "h2h")
    cols = ["elo", "ratings", "efficiency", "fuzzy"]
    ws = np.array([w[c] for c in cols])
    L = np.log(np.clip(df[cols].fillna(0.5), 1e-4, 1 - 1e-4) / (1 - np.clip(df[cols].fillna(0.5), 1e-4, 1 - 1e-4)))
    df["cons"] = 1 / (1 + np.exp(-(L.to_numpy() @ ws) / ws.sum()))
    a, b = consensus.fit_platt(df.cons.tolist(), df.y.tolist())
    df["cal"] = [consensus.sigmoid(a * consensus.logit(v) + b) for v in df.cons]
    db.upsert(con, "calibration", {"market": "h2h", "a": a, "b": b, "n": len(df), "updated": now})
    p = np.clip(df.cal, 1e-4, 1 - 1e-4)
    out["consensus"] = {"brier": round(float(np.mean((p - df.y) ** 2)), 4),
                        "accuracy": round(float(np.mean((p > 0.5) == (df.y == 1))), 4), "platt": [a, b]}
    # curva de confiabilidad usando la probabilidad del favorito
    fav = np.where(df.cal >= 0.5, df.cal, 1 - df.cal)
    hit = np.where(df.cal >= 0.5, df.y, 1 - df.y)
    bins = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
    out["reliability"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (fav >= lo) & (fav < hi)
        if mask.sum():
            out["reliability"].append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "n": int(mask.sum()),
                                       "predicted": round(float(fav[mask].mean()), 3),
                                       "observed": round(float(hit[mask].mean()), 3)})
    out["margin_mae"] = {"ratings": round(float(np.mean(np.abs(df.m_ratings - df.margin))), 2),
                         "efficiency": round(float(np.nanmean(np.abs(df.m_eff - df.margin))), 2)}
    out["total_mae"] = {"ratings": round(float(np.mean(np.abs(df.t_ratings - df.total))), 2),
                        "efficiency": round(float(np.nanmean(np.abs(df.t_eff - df.total))), 2)}
    out["fuzzy_k"] = best_k
    out["ctx_coefs"] = {k: round(v, 3) for k, v in coefs.items()}
    out["half_life"] = hl
    out.update(spread_total_calibration(con, df, now))
    db.set_meta(con, "backtest", out)
    try:                                  # props de jugadores: ajuste y backtest propios
        from .models import props_model
        out["props"] = props_model.fit(con, "pts")
    except Exception as e:                # nunca debe tumbar el backtest de partidos
        out["props"] = {"error": str(e)[:200]}
    return out


def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x) / sqrt(2)))


def spread_total_calibration(con, df, now):
    """Calibra la distribución de margen y total de cada modelo (sesgo y desviación reales)
    y evalúa hándicap/totales contra líneas de referencia (promedio de los modelos, redondeado
    a .5). No son las líneas de las casas: miden qué modelo aporta información útil."""
    dist, res = {}, {"dist": {}, "spreads": {}, "totals": {}, "coverage": {}}
    for m, col in (("elo", "m_elo"), ("ratings", "m_ratings"), ("efficiency", "m_eff")):
        s = df.dropna(subset=[col])
        r = s.margin - s[col]
        dist[m] = {"bias_m": float(r.mean()), "sd_m": float(r.std())}
    for m, col in (("ratings", "t_ratings"), ("efficiency", "t_eff")):
        s = df.dropna(subset=[col])
        r = s.total - s[col]
        dist[m].update({"bias_t": float(r.mean()), "sd_t": float(r.std())})
    db.set_meta(con, "dist_calib", dist)
    res["dist"] = {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in dist.items()}

    # cobertura de intervalos: ¿el resultado real cae en el 50 % / 80 % central predicho?
    for m, col in (("ratings", "m_ratings"), ("efficiency", "m_eff")):
        s = df.dropna(subset=[col])
        z = (s.margin - (s[col] + dist[m]["bias_m"])) / dist[m]["sd_m"]
        res["coverage"][m] = {"int50": round(float(np.mean(np.abs(z) < 0.674)), 3),
                              "int80": round(float(np.mean(np.abs(z) < 1.2816)), 3)}

    # líneas de referencia
    d = df.dropna(subset=["m_eff", "t_eff"]).copy()
    d["L"] = np.round(d[["m_elo", "m_ratings", "m_eff"]].mean(axis=1) * 2) / 2
    d["T"] = np.round(d[["t_ratings", "t_eff"]].mean(axis=1)) + 0.5
    sp = d[d.margin != d.L]
    y_s = (sp.margin > sp.L).astype(float).to_numpy()
    tt = d[d.total != d["T"]]
    y_t = (tt.total > tt["T"]).astype(float).to_numpy()
    for mk, frame, y, cols, line, key in (
            ("spreads", sp, y_s, (("elo", "m_elo"), ("ratings", "m_ratings"), ("efficiency", "m_eff")), "L", "m"),
            ("totals", tt, y_t, (("ratings", "t_ratings"), ("efficiency", "t_eff")), "T", "t")):
        for m, col in cols:
            mu = frame[col] + dist[m][f"bias_{key}"]
            p = np.clip(1 - _phi((frame[line] - mu) / dist[m][f"sd_{key}"]), 1e-4, 1 - 1e-4)
            brier = float(np.mean((p - y) ** 2))
            ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            acc = float(np.mean((p > 0.5) == (y == 1)))
            # acierto cuando el modelo se separa claramente de la línea (p >= 55 % hacia un lado)
            strong = np.abs(p - 0.5) >= 0.05
            acc_s = float(np.mean((p[strong] > 0.5) == (y[strong] == 1))) if strong.any() else None
            res[mk][m] = {"n": int(len(y)), "brier": round(brier, 4), "accuracy": round(acc, 4),
                          "strong_n": int(strong.sum()), "strong_acc": round(acc_s, 4) if acc_s else None}
            db.upsert(con, "model_perf", {"model": m, "market": mk, "n": int(len(y)), "brier": brier,
                                          "logloss": ll, "weight": None, "updated": now})
    return res
