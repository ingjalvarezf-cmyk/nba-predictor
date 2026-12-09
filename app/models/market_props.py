"""Modelo de mercado (probabilidad implícita sin margen) y modelo de props de jugadores."""
import math
from collections import defaultdict

import numpy as np

from .. import db
from .stat_models import phi


# ------------------------------------------------------------------ mercado
def devig_pair(p1, p2):
    """Probabilidades implícitas sin margen (método proporcional) de dos momios decimales."""
    a, b = 1 / p1, 1 / p2
    return a / (a + b), b / (a + b)


def market_book(con, game_id):
    """Agrupa los momios: {(market, player): {outcome: [(point, price, book)]}}."""
    out = defaultdict(lambda: defaultdict(list))
    for o in db.rows(con, "SELECT * FROM odds WHERE game_id=?", (game_id,)):
        out[(o["market"], o["player"])][o["outcome"]].append((o["point"], o["price"], o["book"]))
    return out


def consensus_line(entries):
    """Línea más común y mejor momio disponible para esa línea."""
    if not entries:
        return None, None, None
    pts = [e[0] for e in entries]
    line = max(set(pts), key=pts.count) if pts[0] is not None else None
    same = [e for e in entries if e[0] == line]
    best = max(same, key=lambda e: e[1])
    return line, best[1], best[2]


def fair_prob(entries_a, entries_b, line_a, mirror=False):
    """Prob. sin margen del lado A (mediana entre casas que ofrecen ambos lados).
    mirror=True para hándicap (el otro lado tiene la línea opuesta)."""
    target_b = (-line_a if (mirror and line_a is not None) else line_a)
    b_map = {e[2]: e[1] for e in entries_b if e[0] == target_b}
    probs = [devig_pair(price, b_map[book])[0] for pt, price, book in entries_a
             if pt == line_a and book in b_map]
    if not probs:
        return None
    return float(np.median(probs))


# ------------------------------------------------------------------ props
STAT = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}


def player_projection(con, player, stat, before, n=15, opp_factor=1.0):
    rows = db.rows(con, f"""SELECT pb.{stat} v, pb.minutes m FROM player_box pb JOIN games g ON g.id=pb.game_id
                            WHERE pb.player=? AND g.date<? AND pb.minutes>0 ORDER BY g.date DESC LIMIT ?""",
                   (player, before, n))
    if len(rows) < 5:
        return None
    v = np.array([r["v"] for r in rows], float)
    m = np.array([r["m"] for r in rows], float)
    w = 0.88 ** np.arange(len(v))                       # más peso a lo reciente
    rate = np.sum(v * w) / np.sum(m * w)                # producción por minuto
    mins = np.sum(m[:5] * w[:5]) / np.sum(w[:5])        # minutos recientes
    mean = rate * mins * opp_factor
    sd = max(float(np.sqrt(np.average((v - np.average(v, weights=w)) ** 2, weights=w))), math.sqrt(max(mean, 0.5)))
    return {"mean": float(mean), "sd": sd, "n": len(v), "mins": float(mins)}


def p_over(proj, line, stat):
    if proj is None:
        return None
    if stat in ("fg3m", "ast") and proj["mean"] < 8:   # conteos bajos: Poisson
        lam = proj["mean"]
        k = math.floor(line)
        cdf = sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))
        return 1 - cdf
    return 1 - phi((line - proj["mean"]) / proj["sd"])
