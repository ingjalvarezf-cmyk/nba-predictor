"""Construye la demo completa (BD simulada + backtest + predicciones históricas liquidadas)
y genera preview.html: el tablero con una instantánea incrustada (sin API)."""
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DB_PATH", os.path.join(ROOT, "data", "demo.db"))

from scripts.demo_seed import main as seed  # noqa: E402
from app import backtest, db, features, ladder, pipeline  # noqa: E402
from app.api import snapshot  # noqa: E402

seed(os.environ["DB_PATH"])
today = features.today_str()
with db.session() as con:
    backtest.run(con)
    # predicciones "a ciegas" de los últimos 14 días para poblar el historial de aciertos
    for k in range(14, 0, -1):
        d = (dt.date.fromisoformat(today) - dt.timedelta(days=k)).isoformat()
        saved = db.rows(con, "SELECT id, home_score, away_score FROM games WHERE date=?", (d,))
        con.execute("UPDATE games SET status='pre' WHERE date=?", (d,))
        pipeline.predict_date(con, d)
        con.execute("UPDATE games SET status='post' WHERE date=?", (d,))
    pipeline.settle(con)
    pipeline.predict_date(con, today)
    # un reto de ejemplo con un paso ganado
    ladder.start(con, 100, 10)
    snap = snapshot(con, today)

html = open(os.path.join(ROOT, "app", "static", "index.html"), encoding="utf-8").read()
data = json.dumps(snap, default=str, ensure_ascii=False).replace("<", "\\u003c")
html = html.replace("<script>\n{", f"<script>window.SNAPSHOT={data};</script>\n<script>\n{{", 1)
out = os.path.join(ROOT, "preview.html")
open(out, "w", encoding="utf-8").write(html)
print("preview:", out, len(html) // 1024, "KB")
