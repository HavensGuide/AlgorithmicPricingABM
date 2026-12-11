"""Calibrate taste noise (mu) and mean basket value (v_mean).

Targets, for two stores with personalized pricing banned:
  * basket price $100 with a $75 cost, a 25% gross margin, in line with
    US supermarket gross margins of roughly 25 to 30 percent;
  * 80% of shoppers buy from one of the two stores (the rest shop elsewhere).
Writes params.json.
"""
import json
import numpy as np
from scipy.optimize import fsolve
from model import Market, DEFAULTS

TARGET_PRICE, TARGET_INSIDE = 100.0, 0.80


def gap(x):
    mu, vm = x
    m = Market(2, mu=mu, v_mean=vm, n_consumers=3000)
    p = m.solve("ban")
    o = m.outcomes(p)
    return [p[0, 0] - TARGET_PRICE, o["buy"].mean() - TARGET_INSIDE]


if __name__ == "__main__":
    mu, vm = fsolve(gap, [DEFAULTS["mu"], DEFAULTS["v_mean"]], xtol=1e-6)
    print("mu %.3f  v_mean %.3f  residual %s" % (mu, vm, np.round(gap([mu, vm]), 4)))
    json.dump({"mu": round(float(mu), 4), "v_mean": round(float(vm), 4)}, open("params.json", "w"), indent=1)
