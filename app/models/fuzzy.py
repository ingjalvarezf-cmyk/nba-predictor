"""Motor de lógica difusa tipo Mamdani (implementado desde cero, sin dependencias).

Se usan dos sistemas:
* `FuzzyGameModel`: estima la ventaja del local combinando fuerza (rating), forma reciente,
  descanso e impacto de lesiones. Devuelve una probabilidad de victoria.
* `FuzzyConfidence`: califica la confianza (0-100) de un pronóstico combinando la probabilidad
  de consenso, el acuerdo entre modelos, la ventaja contra el mercado y la calidad de datos.
"""
import math

import numpy as np


def trap(x, a, b, c, d):
    if x <= a or x >= d:
        return 1.0 if (a == b and x <= a) or (c == d and x >= d) else 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def tri(x, a, b, c):
    return trap(x, a, b, b, c)


class Var:
    def __init__(self, lo, hi, sets):
        self.lo, self.hi, self.sets = lo, hi, sets  # sets: name -> callable(x)

    def fuzzify(self, x):
        x = min(max(x, self.lo), self.hi)
        return {k: f(x) for k, f in self.sets.items()}


class Mamdani:
    def __init__(self, inputs: dict, output: Var, rules: list, res=201):
        self.inputs, self.output, self.rules = inputs, output, rules
        self.grid = np.linspace(output.lo, output.hi, res)
        self.out_mf = {k: np.array([f(v) for v in self.grid]) for k, f in output.sets.items()}

    def infer(self, **vals):
        mu = {k: self.inputs[k].fuzzify(v) for k, v in vals.items()}
        agg = np.zeros_like(self.grid)
        fired = []
        for antecedent, consequent, weight in self.rules:
            # AND = mínimo; se ignoran variables no provistas
            terms = [mu[var][term] for var, term in antecedent.items() if var in mu]
            if len(terms) < len(antecedent):
                continue
            s = min(terms) * weight
            if s > 0:
                agg = np.maximum(agg, np.minimum(s, self.out_mf[consequent]))
                fired.append((antecedent, consequent, round(float(s), 3)))
        if agg.sum() == 0:
            return (self.output.lo + self.output.hi) / 2, fired
        return float((agg * self.grid).sum() / agg.sum()), fired  # centroide


# ------------------------------------------------------------------ ventaja del partido
def _five(lo, hi):
    s = (hi - lo) / 4
    return {
        "muy_neg": lambda x: trap(x, lo, lo, lo + s * 0.5, lo + s * 1.5),
        "neg": lambda x: tri(x, lo + s * 0.5, lo + s * 1.3, lo + s * 2),
        "cero": lambda x: tri(x, lo + s * 1.3, lo + s * 2, lo + s * 2.7),
        "pos": lambda x: tri(x, lo + s * 2, lo + s * 2.7, lo + s * 3.5),
        "muy_pos": lambda x: trap(x, lo + s * 2.5, lo + s * 3.5, hi, hi),
    }


class FuzzyGameModel:
    name = "fuzzy"

    def __init__(self):
        rating = Var(-16, 16, _five(-16, 16))      # margen esperado por ratings (pts)
        frm = Var(-12, 12, {"mala": lambda x: trap(x, -12, -12, -6, 0), "neutra": lambda x: tri(x, -5, 0, 5),
                            "buena": lambda x: trap(x, 0, 6, 12, 12)})
        rest = Var(-3, 3, {"desv": lambda x: trap(x, -3, -3, -2, 0), "igual": lambda x: tri(x, -1.5, 0, 1.5),
                           "vent": lambda x: trap(x, 0, 2, 3, 3)})
        inj = Var(-8, 8, {"perj": lambda x: trap(x, -8, -8, -4, -0.5), "neutro": lambda x: tri(x, -2, 0, 2),
                          "benef": lambda x: trap(x, 0.5, 4, 8, 8)})
        out = Var(-1, 1, {
            "fuerte_visita": lambda x: trap(x, -1, -1, -0.75, -0.45),
            "visita": lambda x: tri(x, -0.7, -0.4, -0.1),
            "parejo": lambda x: tri(x, -0.25, 0, 0.25),
            "local": lambda x: tri(x, 0.1, 0.4, 0.7),
            "fuerte_local": lambda x: trap(x, 0.45, 0.75, 1, 1),
        })
        R = []
        base = {"muy_neg": "fuerte_visita", "neg": "visita", "cero": "parejo", "pos": "local", "muy_pos": "fuerte_local"}
        for t, o in base.items():
            R.append(({"rating": t}, o, 1.0))
        up = {"fuerte_visita": "visita", "visita": "parejo", "parejo": "local", "local": "fuerte_local", "fuerte_local": "fuerte_local"}
        down = {v: k for k, v in up.items() if k != "fuerte_local"}
        down["fuerte_visita"] = "fuerte_visita"
        for t, o in base.items():
            R.append(({"rating": t, "form": "buena", "inj": "benef"}, up[o], 0.8))
            R.append(({"rating": t, "form": "mala", "inj": "perj"}, down[o], 0.8))
            R.append(({"rating": t, "rest": "vent", "inj": "benef"}, up[o], 0.6))
            R.append(({"rating": t, "rest": "desv", "inj": "perj"}, down[o], 0.6))
            R.append(({"rating": t, "inj": "perj"}, down[o], 0.5))
            R.append(({"rating": t, "inj": "benef"}, up[o], 0.5))
        self.sys = Mamdani({"rating": rating, "form": frm, "rest": rest, "inj": inj}, out, R)
        self.k = 2.6  # pendiente logística ventaja->probabilidad (se recalibra en backtest)

    def predict(self, rating_margin, form_diff, rest_diff, inj_diff):
        adv, fired = self.sys.infer(rating=rating_margin, form=form_diff, rest=rest_diff, inj=inj_diff)
        p = 1 / (1 + math.exp(-self.k * adv))
        return p, adv, fired


# ------------------------------------------------------------------ confianza
class FuzzyConfidence:
    def __init__(self):
        prob = Var(0.5, 1.0, {"baja": lambda x: trap(x, .5, .5, .58, .66), "media": lambda x: tri(x, .6, .7, .8),
                              "alta": lambda x: tri(x, .74, .83, .9), "muy_alta": lambda x: trap(x, .85, .92, 1, 1)})
        agree = Var(0, 1, {"baja": lambda x: trap(x, 0, 0, .3, .55), "media": lambda x: tri(x, .4, .6, .8),
                           "alta": lambda x: trap(x, .65, .85, 1, 1)})
        edge = Var(-0.15, 0.2, {"neg": lambda x: trap(x, -.15, -.15, -.05, 0), "neutra": lambda x: tri(x, -.03, 0, .04),
                                "pos": lambda x: trap(x, .02, .07, .2, .2)})
        dq = Var(0, 1, {"pobre": lambda x: trap(x, 0, 0, .3, .6), "buena": lambda x: trap(x, .4, .8, 1, 1)})
        out = Var(0, 100, {"muy_baja": lambda x: trap(x, 0, 0, 10, 30), "baja": lambda x: tri(x, 15, 35, 50),
                           "media": lambda x: tri(x, 40, 55, 70), "alta": lambda x: tri(x, 60, 75, 88),
                           "muy_alta": lambda x: trap(x, 80, 92, 100, 100)})
        R = [
            ({"dq": "pobre"}, "muy_baja", 1.0),
            ({"agree": "baja"}, "baja", 1.0),
            ({"prob": "baja"}, "baja", 1.0),
            ({"prob": "media", "agree": "media"}, "media", 1.0),
            ({"prob": "media", "agree": "alta", "edge": "pos"}, "alta", 1.0),
            ({"prob": "alta", "agree": "media"}, "media", 1.0),
            ({"prob": "alta", "agree": "alta", "dq": "buena"}, "alta", 1.0),
            ({"prob": "muy_alta", "agree": "alta", "dq": "buena"}, "muy_alta", 1.0),
            ({"prob": "muy_alta", "agree": "media"}, "alta", 1.0),
            ({"edge": "neg"}, "baja", 0.7),
            ({"edge": "pos", "agree": "alta"}, "muy_alta", 0.6),
        ]
        self.sys = Mamdani({"prob": prob, "agree": agree, "edge": edge, "dq": dq}, out, R)

    def score(self, prob, agreement, edge, data_quality):
        kw = {"prob": prob, "agree": agreement, "dq": data_quality}
        if edge is not None:
            kw["edge"] = edge
        val, _ = self.sys.infer(**kw)
        return round(val, 1)
