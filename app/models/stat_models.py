"""Modelos estadísticos de equipo.

1. Elo con margen de victoria (estilo FiveThirtyEight) y regresión entre temporadas.
2. Ratings ofensivo/defensivo por regresión ridge ponderada en el tiempo (tipo Massey bayesiano).
3. Eficiencia por posesión ajustada por rival (ORtg/DRtg/ritmo, estilo KenPom).

Cada modelo entrega margen esperado (local - visita), total esperado y desviaciones,
de donde salen probabilidades para ganador, hándicap y altas/bajas con una normal.
"""
import math

import numpy as np
import pandas as pd

from .. import config
from ..features import decay_weights

SQ2 = math.sqrt(2)


def phi(x):
    return 0.5 * (1 + math.erf(x / SQ2))


class GameDist:
    """Distribución normal de margen y total para un partido."""

    def __init__(self, margin, total, sd_m=12.0, sd_t=18.0):
        self.margin, self.total, self.sd_m, self.sd_t = margin, total, sd_m, sd_t

    def p_home_win(self):
        return phi(self.margin / self.sd_m)

    def p_cover(self, side, line):
        """side 'home'/'away', line = hándicap de ese lado (p.ej. -5.5)."""
        m = self.margin if side == "home" else -self.margin
        return phi((m + line) / self.sd_m)

    def p_total(self, side, line):
        if self.total is None:
            return None
        p_over = 1 - phi((line - self.total) / self.sd_t)
        return p_over if side == "Over" else 1 - p_over


# ----------------------------------------------------------------- 1. Elo
class Elo:
    name = "elo"

    def __init__(self, k=20, hca=70, revert=0.75):
        self.k, self.hca, self.revert = k, hca, revert
        self.r = {}

    def fit(self, hist: pd.DataFrame, ref_date=None):
        self.r = {}
        season = None
        for g in hist.itertuples():
            if season is not None and g.season != season:
                self.r = {t: 1505 + self.revert * (v - 1505) for t, v in self.r.items()}
            season = g.season
            rh, ra = self.r.get(g.home, 1505), self.r.get(g.away, 1505)
            diff = rh + self.hca - ra
            exp = 1 / (1 + 10 ** (-diff / 400))
            res = 1.0 if g.margin > 0 else 0.0
            mov = abs(g.margin)
            mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * (diff if res else -diff))
            delta = self.k * mult * (res - exp)
            self.r[g.home], self.r[g.away] = rh + delta, ra - delta
        return self

    def predict(self, home, away, adj=0.0, total=None):
        diff = self.r.get(home, 1505) + self.hca - self.r.get(away, 1505)
        margin = diff / 28.0 + adj
        return GameDist(margin, total, 12.5)


# ----------------------------------------------------------------- 2. Ratings O/D ridge
class RidgeOD:
    name = "ratings"

    def fit(self, hist: pd.DataFrame, ref_date):
        teams = sorted(set(hist.home) | set(hist.away))
        self.teams = teams
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        w = decay_weights(hist.date, ref_date)
        rows, y, ww = [], [], []
        # incógnitas: [mu, hca, o_1..o_n, d_1..d_n]; pts = mu + hca*home + o_team - d_opp
        for g, wi in zip(hist.itertuples(), w):
            for team, opp, pts, home in ((g.home, g.away, g.home_score, 1), (g.away, g.home, g.away_score, 0)):
                x = np.zeros(2 + 2 * n)
                x[0], x[1] = 1, home
                x[2 + idx[team]] = 1
                x[2 + n + idx[opp]] = -1
                rows.append(x)
                y.append(pts)
                ww.append(wi)
        X, y, W = np.array(rows), np.array(y, float), np.array(ww)
        lam = np.full(X.shape[1], config.RIDGE_LAMBDA)
        lam[:2] = 1e-6
        A = X.T @ (X * W[:, None]) + np.diag(lam)
        beta = np.linalg.solve(A, X.T @ (W * y))
        self.mu, self.hca = beta[0], beta[1]
        self.o = dict(zip(teams, beta[2:2 + n]))
        self.d = dict(zip(teams, beta[2 + n:]))
        # desviaciones residuales ponderadas
        pm = np.array([self._pts(g.home, g.away, 1) - self._pts(g.away, g.home, 0) for g in hist.itertuples()])
        pt = np.array([self._pts(g.home, g.away, 1) + self._pts(g.away, g.home, 0) for g in hist.itertuples()])
        self.sd_m = max(10.0, float(np.sqrt(np.average((hist.margin.to_numpy() - pm) ** 2, weights=w))))
        self.sd_t = max(14.0, float(np.sqrt(np.average((hist.total.to_numpy() - pt) ** 2, weights=w))))
        return self

    def _pts(self, team, opp, home):
        return self.mu + self.hca * home + self.o.get(team, 0) - self.d.get(opp, 0)

    def predict(self, home, away, adj=0.0):
        ph, pa = self._pts(home, away, 1), self._pts(away, home, 0)
        return GameDist(ph - pa + adj, ph + pa, self.sd_m, self.sd_t)

    def power(self):
        return {t: self.o[t] + self.d[t] for t in self.teams}


# ----------------------------------------------------------------- 3. Eficiencia por posesión
class Efficiency:
    name = "efficiency"

    def fit(self, hist: pd.DataFrame, ref_date, iters=12):
        h = hist.dropna(subset=["home_poss", "away_poss"])
        if len(h) < 30:
            self.ok = False
            return self
        self.ok = True
        poss = (h.home_poss + h.away_poss) / 2
        w = decay_weights(h.date, ref_date)
        recs = []
        for g, p, wi in zip(h.itertuples(), poss, w):
            recs.append((g.home, g.away, 100 * g.home_score / p, p, wi, 1))
            recs.append((g.away, g.home, 100 * g.away_score / p, p, wi, 0))
        df = pd.DataFrame(recs, columns=["team", "opp", "ortg", "pace", "w", "home"])
        self.lg = float(np.average(df.ortg, weights=df.w))
        self.lg_pace = float(np.average(df.pace, weights=df.w))
        self.hca_rtg = float(np.average(df.ortg[df.home == 1], weights=df.w[df.home == 1]) - self.lg)
        teams = sorted(set(df.team))
        O = dict.fromkeys(teams, self.lg)
        D = dict.fromkeys(teams, self.lg)
        P = dict.fromkeys(teams, self.lg_pace)
        for _ in range(iters):
            df["o_adj"] = df.ortg - df.home.map({1: self.hca_rtg, 0: -self.hca_rtg}) - (df.opp.map(D) - self.lg)
            df["d_adj"] = df.ortg + df.home.map({1: -self.hca_rtg, 0: self.hca_rtg}) - (df.team.map(O) - self.lg)
            df["p_adj"] = df.pace - (df.opp.map(P) - self.lg_pace)
            prior = 6.0  # partidos virtuales al promedio (encogimiento bayesiano)
            for t, grp in df.groupby("team"):
                sw = grp.w.sum()
                O[t] = (np.sum(grp.o_adj * grp.w) + prior * self.lg) / (sw + prior)
                P[t] = (np.sum(grp.p_adj * grp.w) + prior * self.lg_pace) / (sw + prior)
            for t, grp in df.groupby("opp"):
                sw = grp.w.sum()
                D[t] = (np.sum(grp.d_adj * grp.w) + prior * self.lg) / (sw + prior)
        self.O, self.D, self.P = O, D, P
        return self

    def predict(self, home, away, adj=0.0):
        if not getattr(self, "ok", False):
            return None
        pace = self.P.get(home, self.lg_pace) + self.P.get(away, self.lg_pace) - self.lg_pace
        oh = self.O.get(home, self.lg) + self.D.get(away, self.lg) - self.lg + self.hca_rtg
        oa = self.O.get(away, self.lg) + self.D.get(home, self.lg) - self.lg - self.hca_rtg
        ph, pa = oh * pace / 100, oa * pace / 100
        return GameDist(ph - pa + adj, ph + pa, 12.0, 18.0)
