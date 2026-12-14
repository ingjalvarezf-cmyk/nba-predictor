"""Pruebas básicas: python -m pytest -q"""
import math

from app.consensus import fit_platt, logit, sigmoid
from app.models.fuzzy import FuzzyConfidence, FuzzyGameModel
from app.models.market_props import devig_pair
from app.models.stat_models import GameDist
from app.teams import canon


def test_devig():
    a, b = devig_pair(1.30, 3.40)
    assert abs(a + b - 1) < 1e-9 and a > 0.7


def test_gamedist_symmetry():
    d = GameDist(5, 220, 12, 18)
    assert abs(d.p_cover("home", -5) - 0.5) < 1e-9
    assert abs(d.p_total("Over", 220) - 0.5) < 1e-9
    assert d.p_home_win() > 0.6


def test_fuzzy_monotonic():
    fz = FuzzyGameModel()
    ps = [fz.predict(m, 0, 0, 0)[0] for m in (-12, -4, 0, 4, 12)]
    assert all(x < y for x, y in zip(ps, ps[1:]))
    assert abs(fz.predict(0, 0, 0, 0)[0] - 0.5) < 0.02


def test_confidence_range():
    fc = FuzzyConfidence()
    assert fc.score(0.9, 0.9, 0.05, 1) > fc.score(0.6, 0.4, -0.05, 0.3)


def test_platt_identity():
    import random
    random.seed(1)
    p = [random.uniform(0.3, 0.9) for _ in range(3000)]
    y = [1 if random.random() < v else 0 for v in p]
    a, b = fit_platt(p, y)
    assert abs(a - 1) < 0.15 and abs(b) < 0.1
    assert math.isclose(sigmoid(logit(0.7)), 0.7, rel_tol=1e-6)


def test_canon():
    assert canon("Los Angeles Clippers") == "LA Clippers"
    assert canon("Philadelphia 76ers") == "Philadelphia 76ers"


def test_props_names_and_probability():
    from app.models.props_model import norm_name, p_over
    assert norm_name("Jaren Jackson Jr.") == norm_name("Jaren Jackson")
    assert norm_name("Nikola Jokić") == "nikola jokic"
    proj = {"mean": 24.0, "sd": 7.0}
    assert p_over(proj, 20.5) > 0.6 > p_over(proj, 27.5)
    assert abs(p_over(proj, 24.0, cal=(0.9, 0.0)) - 0.5) < 1e-6


def test_schedule_flags():
    import pandas as pd
    from app.features import schedule_flags
    hist = pd.DataFrame({"date": ["2026-12-10", "2026-12-12", "2026-12-13"],
                         "home": ["Boston Celtics", "LA Clippers", "Los Angeles Lakers"],
                         "away": ["Utah Jazz", "Utah Jazz", "Utah Jazz"],
                         "margin": [3, -4, 5], "home_score": [100, 96, 110], "away_score": [97, 100, 105]})
    f = schedule_flags(hist, "Utah Jazz", "2026-12-14", "Boston Celtics")
    assert f["b2b"] == 1 and f["g3in4"] == 1 and f["tz"] == 3
