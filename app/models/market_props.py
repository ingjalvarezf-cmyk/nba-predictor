"""Modelo de mercado (probabilidad implícita sin margen) y modelo de props de jugadores."""
from collections import defaultdict

import numpy as np

from .. import db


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


def line_move(con, game_id, home, away):
    """Movimiento desde la apertura: hándicap del local y prob. sin margen del local."""
    out = {}
    for tbl, key in (("odds_open", "open"), ("odds", "now")):
        sp = [r["point"] for r in db.rows(con, f"SELECT point FROM {tbl} WHERE game_id=? AND market='spreads' AND outcome=?",
                                          (game_id, home)) if r["point"] is not None]
        bk = {}
        for r in db.rows(con, f"SELECT book, outcome, price FROM {tbl} WHERE game_id=? AND market='h2h'", (game_id,)):
            bk.setdefault(r["book"], {})[r["outcome"]] = r["price"]
        ps = [devig_pair(b[home], b[away])[0] for b in bk.values() if home in b and away in b]
        out[key] = {"spread": round(float(np.median(sp)), 1) if sp else None,
                    "p_home": round(float(np.mean(ps)), 3) if ps else None}
    o, n = out["open"], out["now"]
    if o["spread"] is None or n["spread"] is None:
        return None
    return {"spread_open": o["spread"], "spread_now": n["spread"], "spread_move": round(n["spread"] - o["spread"], 1),
            "p_open": o["p_home"], "p_now": n["p_home"]}


# ------------------------------------------------------------------ props
STAT = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}
