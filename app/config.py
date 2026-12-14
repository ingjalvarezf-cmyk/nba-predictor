"""Configuración central. Todo se puede sobreescribir con variables de entorno o un archivo .env."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv():
    env = BASE_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _f(name, default):
    return float(os.getenv(name, default))


def _i(name, default):
    return int(os.getenv(name, default))


DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "data" / "nba.db"))
TIMEZONE = os.getenv("TIMEZONE", "America/Mexico_City")

# --- The Odds API ---
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "")
ODDS_REGIONS = os.getenv("ODDS_REGIONS", "us")
ODDS_BOOKMAKERS = os.getenv("ODDS_BOOKMAKERS", "")  # p.ej. "pinnacle,betmgm" (vacío = todas)
ODDS_REFRESH_HOURS = _f("ODDS_REFRESH_HOURS", 12)    # el plan gratis tiene 500 créditos/mes
# Props de jugadores: con el plan gratis solo puntos, 1 consulta por partido (1 crédito)
PROPS_ENABLED = os.getenv("PROPS_ENABLED", "true").lower() == "true"
PROPS_MARKETS = os.getenv("PROPS_MARKETS", "player_points")
PROPS_MAX_GAMES = _i("PROPS_MAX_GAMES", 5)            # partidos por día
PROPS_WINDOW_HOURS = _f("PROPS_WINDOW_HOURS", 5)      # se consultan en las 5 h previas al partido
BASE_DAILY_CREDITS = _i("BASE_DAILY_CREDITS", 6)      # lo que gastan ganador/hándicap/total al día

# Líneas alternativas (solo partidos con favorito claro; 1 crédito por partido y mercado)
ALT_LINES_ENABLED = os.getenv("ALT_LINES_ENABLED", "true").lower() == "true"
ALT_MARKETS = os.getenv("ALT_MARKETS", "alternate_spreads")
ALT_MAX_GAMES = int(os.getenv("ALT_MAX_GAMES", 2))          # por día
ALT_MIN_FAV_PROB = float(os.getenv("ALT_MIN_FAV_PROB", 0.72))  # prob. sin margen del favorito
ODDS_MIN_REMAINING = int(os.getenv("ODDS_MIN_REMAINING", 40))   # reserva de créditos

# --- Recolección ---
COLLECT_EVERY_MIN = _i("COLLECT_EVERY_MIN", 30)
HTTP_DELAY_SEC = _f("HTTP_DELAY_SEC", 0.6)

# --- Modelo ---
HOME_ADV_PTS = _f("HOME_ADV_PTS", 2.3)
DECAY_HALF_LIFE_DAYS = _f("DECAY_HALF_LIFE_DAYS", 70)   # el backtest la re-elige cada semana
RIDGE_LAMBDA = _f("RIDGE_LAMBDA", 6.0)
MIN_GAMES_TEAM = _i("MIN_GAMES_TEAM", 5)

# --- Escalera ---
LADDER_TARGET = _f("LADDER_TARGET", 1.30)
LADDER_MIN_PRICE = _f("LADDER_MIN_PRICE", 1.24)
LADDER_MAX_PRICE = _f("LADDER_MAX_PRICE", 1.40)
LADDER_MIN_PROB = _f("LADDER_MIN_PROB", 0.80)     # prob. conservadora mínima del paso
LADDER_MIN_EDGE = _f("LADDER_MIN_EDGE", 0.0)      # valor esperado mínimo (p*momio-1)
LADDER_MAX_LEGS = _i("LADDER_MAX_LEGS", 3)
LADDER_COMBO_MIN_PRICE = _f("LADDER_COMBO_MIN_PRICE", 1.20)   # combinadas de 2: momio total 1.20-1.30
LADDER_COMBO_MAX_PRICE = _f("LADDER_COMBO_MAX_PRICE", 1.30)
LADDER_COMBO_LEG_MIN_PROB = _f("LADDER_COMBO_LEG_MIN_PROB", 0.72)   # filtro previo por selección
LADDER_MIN_CONFIDENCE = _f("LADDER_MIN_CONFIDENCE", 50)   # selección simple
LADDER_LEG_MIN_CONF = _f("LADDER_LEG_MIN_CONF", 40)       # cada selección de una combinada
LADDER_LEG_MIN_PROB = _f("LADDER_LEG_MIN_PROB", 0.82)     # prob. conservadora mínima por selección

# Escalera automática (registro público de la escalera que sigue el sistema por sí solo)
AUTO_LADDER = os.getenv("AUTO_LADDER", "false").lower() == "true"
AUTO_LADDER_STAKE = _f("AUTO_LADDER_STAKE", 100)
AUTO_LADDER_GOAL = _i("AUTO_LADDER_GOAL", 10)
