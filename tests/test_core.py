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
