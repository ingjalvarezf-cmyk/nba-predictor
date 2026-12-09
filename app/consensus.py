"""Motor de consenso entre modelos.

1. Agregación por *log-odds* ponderado (pooling logarítmico) con pesos que dependen del
   desempeño histórico de cada modelo (Brier score) en cada mercado.
2. Calibración de Platt aprendida con resultados reales (cuando hay suficientes muestras).
3. Acuerdo entre modelos, probabilidad conservadora y ventaja (edge) frente al momio.
4. Calificación de confianza con un sistema difuso.
"""
import json
import math

import numpy as np

from . import db
from .models.fuzzy import FuzzyConfidence

DEFAULT_W = {
    "h2h": {"elo": 1.0, "ratings": 1.2, "efficiency": 1.2, "fuzzy": 0.9, "market": 1.8},
    "spreads": {"elo": 0.8, "ratings": 1.2, "efficiency": 1.2, "market": 2.0},
    "totals": {"ratings": 1.0, "efficiency": 1.3, "market": 2.2},
    "props": {"player": 1.0, "market": 1.6},
}
_FC = FuzzyConfidence()


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def base_market(market):
    """Mercado usado para pesos y calibración (las líneas alternativas heredan de hándicap/totales)."""
    if market.startswith("player_"):
        return "props"
    return {"alternate_spreads": "spreads", "alternate_totals": "totals"}.get(market, market)


def weights(con, market):
    mk = base_market(market)
    w = dict(DEFAULT_W[mk])
    for r in db.rows(con, "SELECT model, n, brier FROM model_perf WHERE market=?", (mk,)):
        if r["model"] in w and r["n"] >= 80 and r["brier"]:
            # el peso crece rápido cuando el Brier baja (0.25 = moneda al aire)
            w[r["model"]] *= min(4.0, max(0.1, (0.25 / r["brier"]) ** 6))
    return w


def calibration(con, market):
    mk = base_market(market)
    r = con.execute("SELECT a, b, n FROM calibration WHERE market=?", (mk,)).fetchone()
    return (r["a"], r["b"]) if r and r["n"] >= 150 else (1.0, 0.0)


def combine(con, market, probs: dict, price=None, data_quality=1.0):
    probs = {k: v for k, v in probs.items() if v is not None and not math.isnan(v)}
    if not probs:
        return None
    w = weights(con, market)
    ws = np.array([w.get(k, 0.5) for k in probs])
    ls = np.array([logit(v) for v in probs.values()])
    pooled = sigmoid(float(np.sum(ws * ls) / ws.sum()))
    a, b = calibration(con, market)
    cal = sigmoid(a * logit(pooled) + b)
    vals = np.array(list(probs.values()))
    spread = float(np.sqrt(np.average((vals - pooled) ** 2, weights=ws))) if len(vals) > 1 else 0.08
    agreement = max(0.0, 1 - spread / 0.15)
    if len(vals) == 1:
        agreement = min(agreement, 0.4)
    conservative = cal - 0.6 * spread - 0.03 * (1 - data_quality) - (0.02 if len(vals) < 3 else 0)
    edge = cal * price - 1 if price else None
    conf = _FC.score(cal if cal >= 0.5 else 0.5, agreement, edge, data_quality)
    grade = ("A+" if conf >= 85 and (edge or 0) >= 0 else "A" if conf >= 72 else
             "B" if conf >= 58 else "C" if conf >= 40 else "D")
    return {"model_probs": json.dumps({k: round(v, 4) for k, v in probs.items()}),
            "consensus": round(pooled, 4), "calibrated": round(cal, 4),
            "conservative": round(max(conservative, 0.0), 4), "agreement": round(agreement, 3),
            "confidence": conf, "edge": round(edge, 4) if edge is not None else None, "grade": grade}


def fit_platt(p, y, iters=50):
    """Regresión logística de 2 parámetros sobre logit(p) por Newton-Raphson."""
    x = np.array([logit(v) for v in p])
    y = np.asarray(y, float)
    a, b = 1.0, 0.0
    for _ in range(iters):
        z = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([np.sum((z - y) * x), np.sum(z - y)])
        s = z * (1 - z)
        H = np.array([[np.sum(s * x * x), np.sum(s * x)], [np.sum(s * x), np.sum(s)]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-7:
            break
    return float(np.clip(a, 0.5, 1.6)), float(np.clip(b, -0.4, 0.4))
