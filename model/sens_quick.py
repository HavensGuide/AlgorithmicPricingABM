"""Quick robustness scan: draw the hand-set assumptions from wide ranges (Latin
hypercube), recalibrate mu and v_mean to each draw's targets, and record whether
the headline findings keep their sign. Usage: python sens_quick.py START STOP"""
import json, sys, numpy as np
from scipy.optimize import fsolve
from scipy.stats import qmc
from model import Market

RANGES = dict(v_sd=(8, 32), b_sd=(3, 22), income_corr=(0.1, 0.9), margin=(0.18, 0.32), inside=(0.65, 0.9))
N_DRAWS = 40
X = qmc.scale(qmc.LatinHypercube(d=len(RANGES), seed=5).random(N_DRAWS), *zip(*RANGES.values()))

def calib(kw, margin, inside):
    cost = 100 * (1 - margin)
    def gap(x):
        m = Market(2, mu=x[0], v_mean=x[1], cost=cost, n_consumers=1500, n_draws=64, **kw)
        p = m.solve("ban"); return [p[0, 0] - 100, m.outcomes(p)["buy"].mean() - inside]
    mu, vm = fsolve(gap, [10, 114], xtol=1e-5)
    return dict(mu=mu, v_mean=vm, cost=cost, n_consumers=1500, n_draws=64, **kw)

def one(i):
    d = dict(zip(RANGES, X[i]))
    kw = calib(dict(v_sd=d["v_sd"], b_sd=d["b_sd"], income_corr=d["income_corr"]), d["margin"], d["inside"])
    res = {k: float(v) for k, v in d.items()}
    res["mu"] = float(kw["mu"]); res["conv"] = True
    for J, rv in ((1, "both"), (2, "both"), (2, "value"), (4, "both"), (4, "value")):
        m = Market(J, **kw); ob = m.outcomes(m.solve("ban")); o = m.outcomes(m.solve("allow", 1.0, reveals=rv, max_iter=300))
        res["conv"] &= bool(m.converged)
        dc = 52 * (o["cs"] - ob["cs"])
        res[f"J{J}_{rv}"] = float(dc.mean())
        res[f"J{J}_{rv}_grad"] = float(dc[m.quintile == 0].mean() - dc[m.quintile == 4].mean())
        res[f"J{J}_{rv}_naive"] = o["naive_el"]
    return res

if __name__ == "__main__":
    from multiprocessing import Pool
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as pool:
        out = pool.map(one, range(a, b))
    json.dump(out, open(f"sens_{a}.json", "w"))
    print("done", a, b)
