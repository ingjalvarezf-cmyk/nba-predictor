"""Comandos de línea:
  python manage.py init                       crea la base de datos
  python manage.py backfill 2025-10-21 2026-04-12   descarga histórico de ESPN
  python manage.py cycle                      recolecta + momios + predice (una vez)
  python manage.py backtest                   valida y recalibra los modelos
  python manage.py predict [YYYY-MM-DD]       solo predice
  python manage.py ladder [YYYY-MM-DD]        sugerencia de escalera en consola
  python manage.py bootstrap                  si la base está vacía, descarga ~14 meses y calibra
  python manage.py export carpeta             genera el sitio estático (para GitHub Pages)
"""
import datetime as dt
import json
import logging
import sys

from app import backtest, db, features, ladder, pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    db.init()
    if cmd == "init":
        print("Base de datos lista")
    elif cmd == "backfill":
        from app.collectors import espn
        with db.session() as con:
            espn.backfill(con, dt.date.fromisoformat(argv[2]), dt.date.fromisoformat(argv[3]))
    elif cmd == "cycle":
        # --auto: respeta ODDS_REFRESH_HOURS (para ejecuciones programadas frecuentes)
        print(pipeline.run_cycle(force_odds="--auto" not in argv))
    elif cmd == "backtest":
        with db.session() as con:
            if "--diario" in argv:
                hoy = features.today_str()
                if db.get_meta(con, "backtest_dia") == hoy:
                    print("backtest de hoy ya hecho")
                    return
            out = backtest.run(con)
            db.set_meta(con, "backtest_dia", features.today_str())
            print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    elif cmd == "predict":
        with db.session() as con:
            print(pipeline.predict_date(con, argv[2] if len(argv) > 2 else features.today_str()))
    elif cmd == "ladder":
        with db.session() as con:
            s = ladder.suggest(con, argv[2] if len(argv) > 2 else features.today_str())
            print(json.dumps(s["best"] or s["skip_reason"], indent=1, ensure_ascii=False))
    elif cmd == "bootstrap":
        from app.collectors import espn
        with db.session() as con:
            n = con.execute("SELECT COUNT(*) FROM games WHERE status='post'").fetchone()[0]
            if n < 400:
                y = dt.date.today() - dt.timedelta(days=1)
                espn.backfill(con, y - dt.timedelta(days=430), y)
                print(json.dumps(backtest.run(con).get("consensus"), ensure_ascii=False))
            else:
                print(f"Base con {n} partidos: no hace falta bootstrap")
    elif cmd == "export":
        export(argv[2] if len(argv) > 2 else "site")
    else:
        print(__doc__)


def export(folder):
    """Sitio estático: el tablero con las instantáneas de hoy y del próximo día con partidos."""
    from pathlib import Path
    from app.api import STATIC, snapshot
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    today = features.today_str()
    snaps = {}
    with db.session() as con:
        from app.api import results_map
        snaps[today] = snapshot(con, today, False)
        nxt = snaps[today].get("next_date")
        if nxt:
            snaps[nxt] = snapshot(con, nxt, False)
        prev = con.execute("SELECT MAX(date) d FROM games WHERE date<? AND status='post'", (today,)).fetchone()["d"]
        if prev:
            snaps[prev] = snapshot(con, prev, False)
        results = results_map(con)
    data = json.dumps(snaps, default=str, ensure_ascii=False).replace("<", "\\u003c")
    stamp = dt.datetime.utcnow().isoformat()
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    res_json = json.dumps(results, ensure_ascii=False).replace("<", "\\u003c")
    inject = (f"<script>window.SNAPSHOTS={data};window.RESULTS={res_json};window.PUBLIC_MODE=true;"
              f"window.GENERATED_AT='{stamp}';window.TODAY='{today}';</script>\n<script>\n{{")
    html = html.replace("<script>\n{", inject, 1)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "data.json").write_text(data, encoding="utf-8")
    print(f"sitio generado en {out} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main(sys.argv)
