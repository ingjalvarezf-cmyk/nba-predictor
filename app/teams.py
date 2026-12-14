"""Normalización de nombres de equipos entre ESPN y The Odds API."""
import re
import unicodedata

TEAMS = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
    "GS": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves",
    "NO": "New Orleans Pelicans", "NY": "New York Knicks", "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SA": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTAH": "Utah Jazz", "WSH": "Washington Wizards",
}

# Huso horario estándar (UTC) de cada sede, para medir el cambio de zona horaria por viaje
TZ = {"Atlanta Hawks": -5, "Boston Celtics": -5, "Brooklyn Nets": -5, "Charlotte Hornets": -5,
      "Chicago Bulls": -6, "Cleveland Cavaliers": -5, "Dallas Mavericks": -6, "Denver Nuggets": -7,
      "Detroit Pistons": -5, "Golden State Warriors": -8, "Houston Rockets": -6, "Indiana Pacers": -5,
      "LA Clippers": -8, "Los Angeles Lakers": -8, "Memphis Grizzlies": -6, "Miami Heat": -5,
      "Milwaukee Bucks": -6, "Minnesota Timberwolves": -6, "New Orleans Pelicans": -6, "New York Knicks": -5,
      "Oklahoma City Thunder": -6, "Orlando Magic": -5, "Philadelphia 76ers": -5, "Phoenix Suns": -7,
      "Portland Trail Blazers": -8, "Sacramento Kings": -8, "San Antonio Spurs": -6, "Toronto Raptors": -5,
      "Utah Jazz": -7, "Washington Wizards": -5}

ALIASES = {
    "los angeles clippers": "LA Clippers",
    "la lakers": "Los Angeles Lakers",
    "golden st warriors": "Golden State Warriors",
    "ny knicks": "New York Knicks",
    "utah": "Utah Jazz",
}

_BY_KEY = {}


def _key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", "", s).strip()


for _abbr, _name in TEAMS.items():
    _BY_KEY[_key(_name)] = _name
    _BY_KEY[_key(_abbr)] = _name
for _a, _n in ALIASES.items():
    _BY_KEY[_key(_a)] = _n


def canon(name: str) -> str:
    """Devuelve el nombre canónico (estilo ESPN) o el original si no se reconoce."""
    k = _key(name)
    if k in _BY_KEY:
        return _BY_KEY[k]
    # coincidencia por apodo (última palabra: "Lakers", "76ers")
    last = k.split(" ")[-1] if k else ""
    for full in TEAMS.values():
        if _key(full).endswith(last) and last:
            return full
    return name
