"""Validación walk-forward: para cada fecha se ajustan los modelos SOLO con partidos previos,
se predice y se compara con el resultado. Aprende pesos (Brier), la pendiente del modelo
difuso y la calibración del consenso; también produce la curva de confiabilidad."""
import datetime as dt
import math

import numpy as np
import pandas as pd

from . import consensus, db, features
from .models.fuzzy import FuzzyGameModel
from .models.stat_models import Efficiency, Elo, RidgeOD


def run(con, start=None, end=None, refit_every=7, warmup=150):
    hist_all = features.load_history(con, "9999-12-31")
    if len(hist_all) < warmup + 50:
        return {"error": f"Se necesitan al menos {warmup + 50} partidos terminados (hay {len(hist_all)})."}
    dates = sorted(hist_all.date.unique())
    dates = [d for d in dates if (start is None or d >= start) and (end is None or d <= end)]
    recs, models, last_fit = [], None, None
    fz = FuzzyGameModel()
    for d in dates:
        hist = hist_all[hist_all.date < d]
        if len(hist) < warmup:
            continue
        if models is None or (pd.Timestamp(d) - pd.Timestamp(last_fit)).days >= refit_every:
            models = (Elo().fit(hist), RidgeOD().fit(hist, d), Efficiency().fit(hist, d))
            last_fit = d
        elo, rid, eff = models
        for g in hist_all[hist_all.date == d].itertuples():
            rest_adj = 0.0
            rh, ra = features.rest_days(hist, g.home, d), features.rest_days(hist, g.away, d)
            rest_adj = (-1.6 if rh == 0 else 0) - (-1.6 if ra == 0 else 0) + 0.3 * np.clip(rh - ra, -2, 2)
            dr, de, dl = rid.predict(g.home, g.away, rest_adj), eff.predict(g.home, g.away, rest_adj), \
                elo.predict(g.home, g.away, rest_adj)
            base = np.mean([x.margin - rest_adj for x in (dr, de) if x is not None])
            fd = features.form(hist, g.home) - features.form(hist, g.away)
            _, adv, _ = fz.predict(base, fd, rh - ra, 0.0)
            recs.append({"date": d, "y": float(g.margin > 0), "margin": g.margin, "total": g.total,
                         "elo": dl.p_home_win(), "ratings": dr.p_home_win(),
                         "efficiency": de.p_home_win() if de else np.nan, "adv": adv,
                         "m_elo": dl.margin, "m_ratings": dr.margin, "m_eff": de.margin if de else np.nan,
                         "t_ratings": dr.total, "t_eff": de.total if de else np.nan})
    df = pd.DataFrame(recs)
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
    out.update(spread_total_calibration(con, df, now))
    db.set_meta(con, "backtest", out)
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
