"""Orquestación: recolectar -> ajustar modelos -> predecir -> liquidar -> recalibrar."""
import datetime as dt
import json
import logging
import math

import numpy as np

from . import config, consensus, db, features
from .models.fuzzy import FuzzyGameModel
from .models.market_props import STAT, consensus_line, fair_prob, line_move, market_book
from .models.stat_models import Efficiency, Elo, RidgeOD
from .teams import canon

log = logging.getLogger("pipeline")
_DIST = {}
MIN_HISTORY = 60


def fit_models(hist, date):
    with db.session() as con:
        hl = db.get_meta(con, "decay_half_life")
    if hl:
        config.DECAY_HALF_LIFE_DAYS = float(hl)   # vida media elegida en el backtest
    elo = Elo().fit(hist)
    rid = RidgeOD().fit(hist, date)
    eff = Efficiency().fit(hist, date)
    fz = FuzzyGameModel()
    with db.session() as con:
        k = db.get_meta(con, "fuzzy_k")
    if k:
        fz.k = k
    return elo, rid, eff, fz


def game_model_dists(models, ctx, home, away):
    elo, rid, eff, fz = models
    adj = ctx["rest_adj"] + ctx["inj_adj"]
    d_r = rid.predict(home, away, adj)
    d_e = eff.predict(home, away, adj)
    d_elo = elo.predict(home, away, adj, total=None)
    base = np.mean([d.margin - adj for d in (d_r, d_e) if d is not None])
    p_fz, adv, fired = fz.predict(base, ctx["form_home"] - ctx["form_away"],
                                  ctx["rest_home"] - ctx["rest_away"], ctx["inj_adj"])
    dists = {"elo": d_elo, "ratings": d_r, "efficiency": d_e}
    cal = _DIST.get("v") or {}
    for k, d in dists.items():   # sesgo y desviación aprendidos en el backtest
        c = cal.get(k)
        if d is None or not c:
            continue
        d.margin += c.get("bias_m", 0)
        d.sd_m = max(9.0, c.get("sd_m", d.sd_m))
        if d.total is not None and "sd_t" in c:
            d.total += c.get("bias_t", 0)
            d.sd_t = max(12.0, c["sd_t"])
    return dists, p_fz, adv, fired


def _row(con, g, market, selection, player, line, price, probs, dq, now):
    c = consensus.combine(con, market, probs, price, dq)
    if not c:
        return None
    r = {"game_id": g["id"], "market": market, "selection": selection, "player": player or "",
         "line": line, "price": price, "created": now, "result": None, **c}
    db.upsert(con, "predictions", r)
    return r


def predict_date(con, date: str):
    hist = features.load_history(con, date)
    games = db.rows(con, "SELECT * FROM games WHERE date=? AND status='pre'", (date,))
    if len(hist) < MIN_HISTORY or not games:
        return {"games": len(games), "history": len(hist), "predictions": 0}
    models = fit_models(hist, date)
    _DIST["v"] = db.get_meta(con, "dist_calib")
    now = dt.datetime.utcnow().isoformat()
    n = 0
    for g in games:
        home, away = g["home"], g["away"]
        ctx = features.game_context(con, hist, home, away, date)
        dists, p_fz, adv, fired = game_model_dists(models, ctx, home, away)
        db.set_meta(con, f"ctx:{g['id']}", {
            **{k: v for k, v in ctx.items()}, "fuzzy_adv": adv, "fuzzy_rules": fired[:8],
            "margins": {k: (round(d.margin, 2) if d else None) for k, d in dists.items()},
            "totals": {k: (round(d.total, 1) if d and d.total else None) for k, d in dists.items()},
            "line_move": line_move(con, g["id"], home, away),
        })
        con.execute("DELETE FROM predictions WHERE game_id=? AND result IS NULL", (g["id"],))
        book = market_book(con, g["id"])
        dq = ctx["data_quality"]

        # ---------- ganador
        ml = book.get(("h2h", ""), {})
        for side, team, other in (("home", home, away), ("away", away, home)):
            probs = {k: (d.p_home_win() if side == "home" else 1 - d.p_home_win()) for k, d in dists.items() if d}
            probs["fuzzy"] = p_fz if side == "home" else 1 - p_fz
            _, price, _ = consensus_line(ml.get(team, []))
            fp = fair_prob(ml.get(team, []), ml.get(other, []), None) if price else None
            if fp:
                probs["market"] = fp
            n += bool(_row(con, g, "h2h", team, None, None, price, probs, dq, now))

        # ---------- hándicap
        sp = book.get(("spreads", ""), {})
        for side, team, other in (("home", home, away), ("away", away, home)):
            line, price, _ = consensus_line(sp.get(team, []))
            if line is None:  # sin momios: línea justa del modelo
                m = dists["ratings"].margin
                line = round((-m if side == "home" else m) * 2) / 2 + 0.5 * (1 if side == "home" else -1)
            probs = {k: d.p_cover(side, line) for k, d in dists.items() if d}
            fp = fair_prob(sp.get(team, []), sp.get(other, []), line, mirror=True) if price else None
            if fp:
                probs["market"] = fp
            n += bool(_row(con, g, "spreads", team, None, line, price, probs, dq, now))

        # ---------- altas / bajas
        tot = book.get(("totals", ""), {})
        line, _, _ = consensus_line(tot.get("Over", []))
        if line is None:
            line = round(dists["ratings"].total) + 0.5
        for side, other in (("Over", "Under"), ("Under", "Over")):
            _, price, _ = consensus_line([e for e in tot.get(side, []) if e[0] == line])
            probs = {k: d.p_total(side, line) for k, d in dists.items() if d and k != "elo"}
            fp = fair_prob(tot.get(side, []), tot.get(other, []), line) if price else None
            if fp:
                probs["market"] = fp
            n += bool(_row(con, g, "totals", side, None, line, price, probs, dq, now))

        # ---------- hándicap alternativo (varias líneas por equipo)
        alt = {}
        for (mk, key), outs in book.items():
            if mk != "alternate_spreads":
                continue
            for team, entries in outs.items():
                for pt, price, bk in entries:
                    alt.setdefault((team, pt), []).append((pt, price, bk))
        for (team, pt), entries in alt.items():
            if team not in (home, away):
                continue
            _, price, _ = consensus_line(entries)
            if not (1.12 <= price <= 1.65):
                continue
            side = "home" if team == home else "away"
            other = away if team == home else home
            probs = {k: d.p_cover(side, pt) for k, d in dists.items() if d}
            fp = fair_prob(entries, alt.get((other, -pt), []), pt, mirror=True)
            if fp:
                probs["market"] = fp
            n += bool(_row(con, g, "alternate_spreads", team, f"{pt:+g}", pt, price, probs, dq, now))

        # ---------- props de jugadores (modelo con memoria larga, defensa rival y bajas de compañeros)
        n += _props(con, g, book, date, dq, now)
    db.set_meta(con, "last_predict", {"date": date, "at": now, "n": n})
    return {"games": len(games), "history": len(hist), "predictions": n}


def _props(con, g, book, date, dq, now):
    from .models import props_model as pm
    home, away = g["home"], g["away"]
    # nombres de The Odds API -> nombres de ESPN (sin acentos, sin Jr./III)
    names = {}
    for r in db.rows(con, """SELECT DISTINCT pb.player, pb.team FROM player_box pb JOIN games gg ON gg.id=pb.game_id
                             WHERE pb.team IN (?,?) AND gg.date<? AND gg.date>=?""",
                     (home, away, date, (dt.date.fromisoformat(date) - dt.timedelta(days=60)).isoformat())):
        names[pm.norm_name(r["player"])] = (r["player"], r["team"])
    injured = {}
    for r in db.rows(con, "SELECT team, player, status FROM injuries WHERE team IN (?,?)", (home, away)):
        injured[r["player"]] = features.INJ_WEIGHT.get((r["status"] or "").lower(), 0.3)
    rot = {t: features.rotation(con, t, date) for t in (home, away)}
    n, projs = 0, {}
    for (mk, player), outs in book.items():
        if not mk.startswith("player_") or mk not in STAT:
            continue
        hit = names.get(pm.norm_name(player))
        if not hit:
            continue
        espn_name, team = hit
        if injured.get(espn_name, 0) >= 0.75:     # descartado o dudoso: no se pronostica
            continue
        abs_min = sum(v["mpg"] * injured.get(p, 0) for p, v in rot[team].items() if p != espn_name)
        stat = STAT[mk]
        proj = pm.project(con, espn_name, team, away if team == home else home, date, stat, abs_min)
        line, _, _ = consensus_line(outs.get("Over", []))
        if proj is None or line is None:
            continue
        c = pm.coefs(con, stat)
        po = pm.p_over(proj, line, stat, (c["cal_a"], c["cal_b"]))
        for side, other in (("Over", "Under"), ("Under", "Over")):
            _, price, _ = consensus_line([e for e in outs.get(side, []) if e[0] == line])
            probs = {"player": po if side == "Over" else 1 - po}
            fp = fair_prob(outs.get(side, []), outs.get(other, []), line) if price else None
            if fp:
                probs["market"] = fp
            r = _row(con, g, mk, side, player, line, price, probs, min(dq, proj["n"] / 20), now)
            if r:
                n += 1
                projs[f"{mk}|{player}"] = {
                    "mean": round(proj["mean"], 1), "mins": round(proj["mins"], 1), "avg": round(proj["avg"], 1),
                    "def_factor": proj["def_factor"], "team": team, "abs_min": round(abs_min, 1)}
    if projs:
        ctx = db.get_meta(con, f"ctx:{g['id']}") or {}
        ctx["props"] = projs
        db.set_meta(con, f"ctx:{g['id']}", ctx)
    return n


# ------------------------------------------------------------------ liquidación
def settle(con):
    pend = db.rows(con, """SELECT p.*, g.home, g.away, g.home_score hs, g.away_score as_ FROM predictions p
                           JOIN games g ON g.id=p.game_id WHERE p.result IS NULL AND g.status='post'
                           AND g.home_score IS NOT NULL""")
    for p in pend:
        res = None
        margin = p["hs"] - p["as_"]
        if p["market"] == "h2h":
            res = "win" if (p["selection"] == p["home"]) == (margin > 0) else "loss"
        elif p["market"] in ("spreads", "alternate_spreads"):
            m = margin if p["selection"] == p["home"] else -margin
            v = m + p["line"]
            res = "push" if v == 0 else ("win" if v > 0 else "loss")
        elif p["market"] == "totals":
            v = p["hs"] + p["as_"] - p["line"]
            res = "push" if v == 0 else ("win" if (v > 0) == (p["selection"] == "Over") else "loss")
        elif p["market"] in STAT:
            from .models.props_model import norm_name
            r = next((x for x in db.rows(con, f"SELECT player, {STAT[p['market']]} v, minutes FROM player_box WHERE game_id=?",
                                         (p["game_id"],)) if norm_name(x["player"]) == norm_name(p["player"])), None)
            if r is not None and not (r["minutes"] or 0) > 0:
                r = None      # no jugó: la apuesta se anula
            if r is None:
                res = "void"
            else:
                v = r["v"] - p["line"]
                res = "push" if v == 0 else ("win" if (v > 0) == (p["selection"] == "Over") else "loss")
        if res:
            con.execute("UPDATE predictions SET result=? WHERE game_id=? AND market=? AND selection=? AND player=?",
                        (res, p["game_id"], p["market"], p["selection"], p["player"]))
    update_performance(con)
    return len(pend)


def update_performance(con):
    now = dt.datetime.utcnow().isoformat()
    settled = db.rows(con, "SELECT market, model_probs, calibrated, consensus, result FROM predictions "
                           "WHERE result IN ('win','loss')")
    stats, calib = {}, {}
    for s in settled:
        mk = consensus.base_market(s["market"])
        y = 1.0 if s["result"] == "win" else 0.0
        for model, p in json.loads(s["model_probs"]).items():
            stats.setdefault((model, mk), []).append((p, y))
        stats.setdefault(("consensus", mk), []).append((s["calibrated"], y))
        calib.setdefault(mk, []).append((s["consensus"], y))
    for (model, mk), arr in stats.items():
        if len(arr) < 80:   # con pocas muestras se conserva lo aprendido en el backtest
            continue
        p = np.clip(np.array([a for a, _ in arr]), 1e-4, 1 - 1e-4)
        y = np.array([b for _, b in arr])
        db.upsert(con, "model_perf", {"model": model, "market": mk, "n": len(arr),
                                      "brier": float(np.mean((p - y) ** 2)),
                                      "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                                      "weight": None, "updated": now})
    for mk, arr in calib.items():
        if len(arr) >= 150:
            a, b = consensus.fit_platt([x for x, _ in arr], [y for _, y in arr])
            db.upsert(con, "calibration", {"market": mk, "a": a, "b": b, "n": len(arr), "updated": now})


# ------------------------------------------------------------------ ciclo completo
def run_cycle(collect=True, odds=True, date=None, force_odds=True):
    from .collectors import espn, odds as oddsc
    date = date or features.today_str()
    want_odds = odds
    with db.session() as con:
        if collect:
            espn.refresh_window(con)
            espn.collect_injuries(con)
            espn.collect_news(con)
        if odds and force_odds is False:
            last = db.get_meta(con, "last_odds")
            if last and (dt.datetime.utcnow() - dt.datetime.fromisoformat(last)).total_seconds() < config.ODDS_REFRESH_HOURS * 3600 - 300:
                odds = False   # aún no toca: cuida los créditos
        if odds:
            db.set_meta(con, "last_odds", dt.datetime.utcnow().isoformat())
            oddsc.collect_odds(con)
            nxt = con.execute("SELECT MIN(date) d FROM games WHERE date>=? AND status='pre'", (date,)).fetchone()
            if nxt and nxt["d"]:
                oddsc.collect_alt_lines(con, dt.date.fromisoformat(nxt["d"]))
        if want_odds and config.ODDS_API_KEY:
            oddsc.collect_props(con, dt.date.fromisoformat(date))   # ventana previa a cada partido
        settle(con)
        from . import ladder
        ladder.settle_steps(con)
        out = predict_date(con, date)
        # también el siguiente día con partidos (para tener los pronósticos listos con anticipación)
        nxt = con.execute("SELECT MIN(date) d FROM games WHERE date>? AND status='pre'", (date,)).fetchone()
        if nxt and nxt["d"]:
            out["next"] = {nxt["d"]: predict_date(con, nxt["d"])}
        if config.AUTO_LADDER:
            out["ladder"] = ladder.auto_play(con, date)
    log.info("ciclo %s: %s", date, out)
    return out
