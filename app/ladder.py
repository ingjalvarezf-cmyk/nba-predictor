"""Módulo Reto Escalera (momio objetivo ~1.30 por paso).

Criterio: maximizar la probabilidad *conservadora* de acertar el paso, exigiendo
(1) momio total dentro del rango objetivo, (2) valor esperado no negativo con la
probabilidad calibrada, (3) confianza mínima de cada selección y (4) selecciones de
partidos distintos (evita correlación). Si nada cumple, la recomendación es SALTAR el día.
"""
import datetime as dt
import itertools
import json
import math

from . import config, db


def candidates(con, date):
    rows = db.rows(con, """SELECT p.*, g.home, g.away, g.start_time FROM predictions p JOIN games g ON g.id=p.game_id
                           WHERE g.date=? AND g.status='pre' AND p.price IS NOT NULL AND p.result IS NULL""", (date,))
    # los props de jugadores no entran a la escalera: varían más y su calibración es más débil
    return [r for r in rows if r["price"] > 1.01 and not r["market"].startswith("player_")]


def _label(r):
    if r["market"] == "h2h":
        return f"{r['selection']} gana"
    if r["market"] == "spreads":
        return f"{r['selection']} {r['line']:+g}"
    if r["market"] == "alternate_spreads":
        return f"{r['selection']} {r['line']:+g} (línea alternativa)"
    if r["market"] == "totals":
        return f"{'Más' if r['selection'] == 'Over' else 'Menos'} de {r['line']:g} pts ({r['away']} @ {r['home']})"
    return f"{r['player']} {'más' if r['selection'] == 'Over' else 'menos'} de {r['line']:g} ({r['market'].replace('player_', '')})"


def _leg(c):
    return {"game_id": c["game_id"], "market": c["market"], "selection": c["selection"],
            "player": c["player"], "line": c["line"], "price": c["price"], "label": _label(c),
            "prob": c["calibrated"], "conservative": c["conservative"], "confidence": c["confidence"],
            "grade": c["grade"], "edge": c["edge"], "start_time": c["start_time"],
            "matchup": f"{c['away']} @ {c['home']}"}


def _evaluate(combo):
    lo, hi = config.LADDER_MIN_PRICE, config.LADDER_MAX_PRICE
    if len(combo) == 2:   # combinadas de 2: rango propio de momio total
        lo, hi = config.LADDER_COMBO_MIN_PRICE, config.LADDER_COMBO_MAX_PRICE
    price = math.prod(c["price"] for c in combo)
    p_cal = math.prod(c["calibrated"] for c in combo)
    p_con = math.prod(c["conservative"] for c in combo)
    ev = p_cal * price - 1
    min_conf = min(c["confidence"] for c in combo)
    single = len(combo) == 1
    why = []
    if not lo <= price <= hi:
        why.append(f"momio {price:.2f} fuera de {lo}-{hi}")
    if p_con < config.LADDER_MIN_PROB:
        why.append(f"prob. conservadora {math.floor(p_con * 1000) / 10:.1f}% < {config.LADDER_MIN_PROB:.0%}")
    if ev < config.LADDER_MIN_EDGE:
        why.append(f"valor esperado {ev:+.1%} negativo")
    need_conf = config.LADDER_MIN_CONFIDENCE if single else config.LADDER_LEG_MIN_CONF
    if min_conf < need_conf:
        why.append(f"confianza {min_conf:.0f} < {need_conf:.0f}" + ("" if single else " en una selección"))
    return {"legs": [_leg(c) for c in combo], "n_legs": len(combo), "price": round(price, 3),
            "prob": round(p_cal, 4), "conservative": round(p_con, 4), "ev": round(ev, 4),
            "min_conf": min_conf, "qualifies": not why, "why": why,
            # puntuación: prob. conservadora + pequeña preferencia por menos selecciones y mayor valor
            "score": round(p_con - 0.01 * (len(combo) - 1) + 0.25 * max(ev, 0), 4)}


def suggest(con, date, top=6):
    cands = candidates(con, date)
    lo, hi = config.LADDER_MIN_PRICE, config.LADDER_MAX_PRICE
    singles = [_evaluate([r]) for r in cands if lo - 0.04 <= r["price"] <= hi + 0.05]
    # selecciones aptas para combinar: favoritas, con buena prob. conservadora y una por partido
    clo, chi = config.LADDER_COMBO_MIN_PRICE, config.LADDER_COMBO_MAX_PRICE
    legs = sorted([r for r in cands if 1.03 <= r["price"] <= max(hi, chi) / 1.03
                   and r["conservative"] >= config.LADDER_COMBO_LEG_MIN_PROB],
                  key=lambda r: -r["conservative"])[:40]
    combos = {k: [] for k in range(2, config.LADDER_MAX_LEGS + 1)}
    for k in combos:
        for combo in itertools.combinations(legs, k):
            if len({c["game_id"] for c in combo}) < k:
                continue      # mismo partido = selecciones correlacionadas
            price = math.prod(c["price"] for c in combo)
            rlo, rhi = (clo, chi) if k == 2 else (lo, hi)
            if rlo - 0.01 <= price <= rhi + 0.01:
                combos[k].append(_evaluate(list(combo)))
    for v in combos.values():
        v.sort(key=lambda s: -s["score"])
    singles.sort(key=lambda s: -s["score"])
    pool = singles + [c for v in combos.values() for c in v]
    pool.sort(key=lambda s: (not s["qualifies"], -s["score"]))
    best = next((s for s in pool if s["qualifies"]), None)
    reason = None
    if not best:
        if not db.rows(con, "SELECT 1 FROM predictions p JOIN games g ON g.id=p.game_id WHERE g.date=? AND p.price IS NOT NULL LIMIT 1", (date,)):
            reason = "Todavía no hay momios para los partidos de este día."
        else:
            reason = ("Ninguna opción cumple a la vez momio objetivo, probabilidad conservadora mínima, "
                      "confianza y valor esperado positivo. Recomendación: SALTAR el día y conservar el paso.")
    return {"date": date, "best": best, "alternatives": pool[:top], "skip_reason": reason,
            "singles": singles[:top], "combos2": combos.get(2, [])[:10], "combos3": combos.get(3, [])[:3],
            "leg_pool": len(legs),
            "rules": {"min_price": lo, "max_price": hi, "combo_min_price": clo, "combo_max_price": chi, "min_prob": config.LADDER_MIN_PROB,
                      "min_conf": config.LADDER_MIN_CONFIDENCE, "leg_min_conf": config.LADDER_LEG_MIN_CONF,
                      "leg_min_prob": config.LADDER_LEG_MIN_PROB, "max_legs": config.LADDER_MAX_LEGS}}


# ------------------------------------------------------------------ estado del reto
def current(con):
    lad = con.execute("SELECT * FROM ladders WHERE status='active' ORDER BY id DESC LIMIT 1").fetchone()
    if not lad:
        last = con.execute("SELECT * FROM ladders ORDER BY id DESC LIMIT 1").fetchone()
        return {"active": None, "last": dict(last) if last else None, "history": history(con)}
    lad = dict(lad)
    steps = db.rows(con, "SELECT * FROM ladder_steps WHERE ladder_id=? ORDER BY step", (lad["id"],))
    for s in steps:
        s["legs"] = json.loads(s["legs"])
    return {"active": lad, "steps": steps, "history": history(con)}


def history(con):
    return db.rows(con, "SELECT * FROM ladders ORDER BY id DESC LIMIT 20")


def start(con, stake, goal_steps=10):
    con.execute("UPDATE ladders SET status='abandoned' WHERE status='active'")
    con.execute("INSERT INTO ladders(started, stake, bank, step, goal_steps, status) VALUES(?,?,?,?,?,?)",
                (dt.date.today().isoformat(), stake, stake, 0, goal_steps, "active"))


def place(con, date, legs):
    lad = con.execute("SELECT * FROM ladders WHERE status='active' ORDER BY id DESC LIMIT 1").fetchone()
    if not lad:
        raise ValueError("No hay reto activo")
    pending = con.execute("SELECT 1 FROM ladder_steps WHERE ladder_id=? AND result IS NULL", (lad["id"],)).fetchone()
    if pending:
        raise ValueError("Ya hay un paso pendiente de resultado")
    price = math.prod(l["price"] for l in legs)
    prob = math.prod(l["prob"] for l in legs)
    db.upsert(con, "ladder_steps", {"ladder_id": lad["id"], "step": lad["step"] + 1, "date": date,
                                    "legs": json.dumps(legs), "price": round(price, 3), "prob": round(prob, 4),
                                    "stake": lad["bank"], "result": None})


def settle_steps(con):
    for s in db.rows(con, "SELECT * FROM ladder_steps WHERE result IS NULL"):
        legs = json.loads(s["legs"])
        price, done, lost = 1.0, True, False
        for l in legs:
            r = con.execute("SELECT result FROM predictions WHERE game_id=? AND market=? AND selection=? AND player=?",
                            (l["game_id"], l["market"], l["selection"], l.get("player") or "")).fetchone()
            res = r["result"] if r else None
            if res is None:
                done = False
            elif res == "loss":
                lost = True
            elif res == "win":
                price *= l["price"]
            # push/void: la selección cuenta como 1.00
        if lost:
            con.execute("UPDATE ladder_steps SET result='loss' WHERE ladder_id=? AND step=?", (s["ladder_id"], s["step"]))
            con.execute("UPDATE ladders SET status='busted', bank=0 WHERE id=?", (s["ladder_id"],))
        elif done:
            con.execute("UPDATE ladder_steps SET result='win', price=? WHERE ladder_id=? AND step=?",
                        (round(price, 3), s["ladder_id"], s["step"]))
            lad = con.execute("SELECT * FROM ladders WHERE id=?", (s["ladder_id"],)).fetchone()
            new_bank = round(s["stake"] * price, 2)
            status = "completed" if s["step"] >= lad["goal_steps"] else "active"
            con.execute("UPDATE ladders SET bank=?, step=?, status=? WHERE id=?",
                        (new_bank, s["step"], status, s["ladder_id"]))


def cash_out(con):
    con.execute("UPDATE ladders SET status='cashed' WHERE status='active'")


def survival_table(p_step, price=config.LADDER_TARGET, stake=100, steps=12):
    return [{"steps": n, "survival": round(p_step ** n, 4), "bank": round(stake * price ** n, 2),
             "ev": round(stake * (p_step * price) ** n - stake, 2)} for n in range(1, steps + 1)]


def auto_play(con, date):
    """Escalera automática: si no hay reto activo inicia uno; si no hay paso pendiente y hoy
    (o el próximo día con partidos) hay una opción que cumple, la registra. Nunca juega un
    partido que ya empezó."""
    settle_steps(con)
    lad = con.execute("SELECT * FROM ladders WHERE status='active' ORDER BY id DESC LIMIT 1").fetchone()
    if not lad:
        start(con, config.AUTO_LADDER_STAKE, config.AUTO_LADDER_GOAL)
        lad = con.execute("SELECT * FROM ladders WHERE status='active' ORDER BY id DESC LIMIT 1").fetchone()
    if con.execute("SELECT 1 FROM ladder_steps WHERE ladder_id=? AND result IS NULL", (lad["id"],)).fetchone():
        return "paso pendiente"
    for d in (date, (con.execute("SELECT MIN(date) d FROM games WHERE date>? AND status='pre'", (date,)).fetchone() or {"d": None})["d"]):
        if not d:
            continue
        s = suggest(con, d)
        if s["best"]:
            place(con, d, s["best"]["legs"])
            return f"paso registrado para {d}"
    return "sin opción que cumpla: se salta"
