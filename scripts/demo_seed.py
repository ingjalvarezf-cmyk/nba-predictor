"""Genera una base de datos SIMULADA (equipos reales, partidos y momios ficticios) para probar
todo el sistema sin conexión. Uso: python -m scripts.demo_seed [--db data/demo.db]"""
import argparse
import datetime as dt
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from app import db  # noqa: E402
from app.teams import TEAMS  # noqa: E402

FIRST = ["Jalen", "Marcus", "Tyrese", "Devin", "Andre", "Luka", "Nikola", "Jordan", "Cade", "Evan",
         "Trey", "Malik", "Zion", "Darius", "Keegan", "Paolo", "Scottie", "Josh", "Alperen", "Franz"]
LAST = ["Walker", "Brooks", "Harris", "Mitchell", "Carter", "Reed", "Morgan", "Hayes", "Bennett", "Price",
        "Coleman", "Foster", "Grant", "Hughes", "Jenkins", "Ward", "Perry", "Long", "Barnes", "Ross"]


def main(path, days=75, seed=7):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    if os.path.exists(path):
        os.remove(path)
    db.init(path)
    teams = list(TEAMS.items())
    strength = {n: rng.normal(0, 5) for _, n in teams}
    off = {n: rng.normal(0, 3) for _, n in teams}
    pace = {n: rng.normal(99.5, 2.5) for _, n in teams}
    roster = {}
    for _, n in teams:
        roster[n] = [(f"{random.choice(FIRST)} {random.choice(LAST)}", m, u) for m, u in
                     zip([36, 34, 32, 30, 28, 22, 18, 16, 12, 10], [1.0, .85, .7, .6, .5, .4, .35, .3, .25, .2])]
    today = dt.date.today()
    start = today - dt.timedelta(days=days)
    gid = 401700000
    with db.session(path) as con:
        d = start
        while d <= today + dt.timedelta(days=1):
            names = [n for _, n in teams]
            random.shuffle(names)
            k = random.choice([5, 6, 7, 8, 9])
            for i in range(k):
                h, a = names[2 * i], names[2 * i + 1]
                gid += 1
                start_time = dt.datetime.combine(d, dt.time(1, 0)) + dt.timedelta(days=1, hours=random.choice([0, 1, 2]))
                p = (pace[h] + pace[a]) / 2 + rng.normal(0, 3)
                mh = strength[h] / 2 + off[h] + 2.4 - strength[a] / 2 + off[a] * 0
                eh = 1.13 + (strength[h] / 2 + off[h] - strength[a] / 2 + 1.2) / 100
                ea = 1.13 + (strength[a] / 2 + off[a] - strength[h] / 2 - 1.2) / 100
                hs = int(round(p * eh + rng.normal(0, 8.5)))
                as_ = int(round(p * ea + rng.normal(0, 8.5)))
                if hs == as_:
                    hs += random.choice([2, 3, -2])
                post = d < today
                db.upsert(con, "games", {"id": str(gid), "date": d.isoformat(), "start_time": start_time.isoformat() + "Z",
                                         "season": 2027, "home": h, "away": a, "home_abbr": "", "away_abbr": "",
                                         "home_score": hs if post else None, "away_score": as_ if post else None,
                                         "status": "post" if post else "pre", "boxed": int(post)})
                if post:
                    for team, opp, pts, ih in ((h, a, hs, 1), (a, h, as_, 0)):
                        fga = int(p * 0.88)
                        db.upsert(con, "team_box", {"game_id": str(gid), "team": team, "opp": opp, "is_home": ih,
                                                    "pts": pts, "fgm": int(fga * .47), "fga": fga, "fg3m": 13, "fg3a": 36,
                                                    "ftm": 17, "fta": 22, "oreb": 10, "dreb": 33,
                                                    "tov": int(p - fga + 10 - 0.44 * 22), "ast": 25,
                                                    "poss": float(p)})
                        for j, (pl, mins, usage) in enumerate(roster[team]):
                            m = max(0, mins + rng.normal(0, 3))
                            share = usage / sum(u for _, _, u in roster[team])
                            db.upsert(con, "player_box", {
                                "game_id": str(gid), "player_id": f"{team[:3]}{j}", "player": pl, "team": team,
                                "starter": int(j < 5), "minutes": round(m, 1),
                                "pts": int(max(0, rng.normal(pts * share, 4))),
                                "reb": int(max(0, rng.poisson(9 * usage))), "ast": int(max(0, rng.poisson(6 * usage))),
                                "fg3m": int(rng.poisson(2.6 * usage))})
                else:
                    # momios ficticios con margen del 4.5 % alrededor de una prob. "real" con ruido
                    margin_true = (eh - ea) * p
                    sd = 12
                    ph = 0.5 * (1 + math.erf((margin_true + rng.normal(0, 1.5)) / (sd * math.sqrt(2))))
                    tot = (eh + ea) * p
                    line = round(-margin_true * 2) / 2
                    for bk, vig in (("casa_demo_1", 1.045), ("casa_demo_2", 1.05)):
                        for o, pr in ((h, ph), (a, 1 - ph)):
                            db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "h2h", "outcome": o,
                                                    "player": "", "point": None, "price": round(1 / (pr * vig), 2), "updated": ""})
                        for o, pt in ((h, line), (a, -line)):
                            db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "spreads", "outcome": o,
                                                    "player": "", "point": pt, "price": round(2 / vig, 2), "updated": ""})
                        for o in ("Over", "Under"):
                            db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "totals", "outcome": o,
                                                    "player": "", "point": round(tot) + 0.5, "price": round(2 / vig, 2), "updated": ""})
                        for pl, mins, usage in roster[h][:2]:
                            exp = (hs if False else p * eh) * usage / sum(u for _, _, u in roster[h])
                            for o in ("Over", "Under"):
                                db.upsert(con, "odds", {"game_id": str(gid), "book": bk, "market": "player_points",
                                                        "outcome": o, "player": pl, "point": round(exp) + 0.5,
                                                        "price": round(2 / vig, 2), "updated": ""})
            d += dt.timedelta(days=1)
        # lesiones y noticias ficticias
        for _, n in random.sample(teams, 6):
            pl = roster[n][random.randint(0, 4)][0]
            db.upsert(con, "injuries", {"team": n, "player": pl, "status": random.choice(["Out", "Questionable", "Day-To-Day"]),
                                        "detail": "Molestia (dato simulado)", "updated": today.isoformat()})
        for i, (_, n) in enumerate(random.sample(teams, 5)):
            db.upsert(con, "news", {"id": f"demo{i}", "published": today.isoformat(), "teams": n,
                                    "headline": f"Nota de ejemplo sobre {n}", "description": "Contenido simulado para la demostración.",
                                    "link": "https://www.espn.com/nba/"})
        print("demo listo:", con.execute("SELECT COUNT(*) FROM games").fetchone()[0], "partidos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/demo.db")
    ap.add_argument("--days", type=int, default=75)
    a = ap.parse_args()
    main(a.db, a.days)
