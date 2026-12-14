"""Capa de datos SQLite (sin dependencias externas)."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS games(
  id TEXT PRIMARY KEY, date TEXT, start_time TEXT, season INTEGER,
  home TEXT, away TEXT, home_abbr TEXT, away_abbr TEXT,
  home_score INTEGER, away_score INTEGER, status TEXT, boxed INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_games_date ON games(date);

CREATE TABLE IF NOT EXISTS team_box(
  game_id TEXT, team TEXT, opp TEXT, is_home INTEGER,
  pts INTEGER, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER,
  ftm INTEGER, fta INTEGER, oreb INTEGER, dreb INTEGER, tov INTEGER, ast INTEGER,
  poss REAL, PRIMARY KEY(game_id, team));

CREATE TABLE IF NOT EXISTS player_box(
  game_id TEXT, player_id TEXT, player TEXT, team TEXT, starter INTEGER,
  minutes REAL, pts INTEGER, reb INTEGER, ast INTEGER, fg3m INTEGER,
  PRIMARY KEY(game_id, player_id));
CREATE INDEX IF NOT EXISTS ix_pb_player ON player_box(player);

CREATE TABLE IF NOT EXISTS injuries(
  team TEXT, player TEXT, status TEXT, detail TEXT, updated TEXT,
  PRIMARY KEY(team, player));

CREATE TABLE IF NOT EXISTS lineups(
  game_id TEXT, team TEXT, player TEXT, starter INTEGER, updated TEXT,
  PRIMARY KEY(game_id, team, player));

CREATE TABLE IF NOT EXISTS news(
  id TEXT PRIMARY KEY, published TEXT, headline TEXT, description TEXT,
  link TEXT, teams TEXT);

CREATE TABLE IF NOT EXISTS odds(
  game_id TEXT, book TEXT, market TEXT, outcome TEXT, player TEXT,
  point REAL, price REAL, updated TEXT,
  PRIMARY KEY(game_id, book, market, outcome, player));

CREATE TABLE IF NOT EXISTS odds_open(
  game_id TEXT, book TEXT, market TEXT, outcome TEXT, player TEXT,
  point REAL, price REAL, first_seen TEXT,
  PRIMARY KEY(game_id, book, market, outcome, player));

CREATE TABLE IF NOT EXISTS predictions(
  game_id TEXT, market TEXT, selection TEXT, player TEXT, line REAL,
  price REAL, model_probs TEXT, consensus REAL, calibrated REAL,
  conservative REAL, agreement REAL, confidence REAL, edge REAL, grade TEXT,
  created TEXT, result TEXT,
  PRIMARY KEY(game_id, market, selection, player));

CREATE TABLE IF NOT EXISTS model_perf(
  model TEXT, market TEXT, n INTEGER, brier REAL, logloss REAL, weight REAL,
  updated TEXT, PRIMARY KEY(model, market));

CREATE TABLE IF NOT EXISTS calibration(
  market TEXT PRIMARY KEY, a REAL, b REAL, n INTEGER, updated TEXT);

CREATE TABLE IF NOT EXISTS ladders(
  id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT, stake REAL,
  bank REAL, step INTEGER, goal_steps INTEGER, status TEXT);

CREATE TABLE IF NOT EXISTS ladder_steps(
  ladder_id INTEGER, step INTEGER, date TEXT, legs TEXT, price REAL,
  prob REAL, stake REAL, result TEXT, PRIMARY KEY(ladder_id, step));

CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""


def connect(path=None):
    path = path or config.DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


@contextmanager
def session(path=None):
    con = connect(path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init(path=None):
    with session(path) as con:
        con.executescript(SCHEMA)


def upsert(con, table, row: dict):
    cols = ",".join(row)
    qs = ",".join("?" for _ in row)
    con.execute(f"INSERT OR REPLACE INTO {table}({cols}) VALUES({qs})", list(row.values()))


def rows(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params).fetchall()]


def set_meta(con, k, v):
    upsert(con, "meta", {"k": k, "v": json.dumps(v)})


def get_meta(con, k, default=None):
    r = con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return json.loads(r["v"]) if r else default
