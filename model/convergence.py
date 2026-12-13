"""Numerical convergence checks for model v2. Writes convergence.json.

1. Belief draws: stores' beliefs are importance weights on R prior draws. For the
   best-fitting parameter set (and its gamma = 0.5 refit), both neighborhoods, 10%
   anonymous, rerun the key results at R = 1,024, 2,048, 4,096 (the default) and 8,192.
2. Floor iterations: anonymity-floor runs stop at 300 iterations by default. Rerun the
   floor scenarios with up to 1,500 iterations and compare.
Usage: python convergence.py
"""
import json, os
import numpy as np
from multiprocessing import Pool
from model2 import Site, load_sites
from robust2 import refit_gamma

SITES = load_sites()
DRAWS = [1024, 2048, 4096, 8192]
SCEN = [("allow", "neighborhood"), ("allow", "own"), ("allow", "platform"), ("allow", "full"),
        ("discount", "own"), ("discount", "full"), ("floor", "own"), ("floor", "full")]
r1 = lambda x: round(float(x), 1)


def draws_job(args):
    key, g, R, params = args
    s = Site(SITES[key], n_draws=R).set_params(**params)
    p0, pb0, idn = s.solve("ban"); o0 = s.outcomes(p0, idn)
    out = {}
    for pol, lev in SCEN:
        p, pb, idn2 = s.solve(pol, lev, 0.1, pbar0=pb0); o = s.outcomes(p, idn2); d = 52 * (o["cs"] - o0["cs"])
        out[f"{pol}|{lev}"] = dict(shoppers=r1(d.mean()), stores=r1(52 * (o["profit"] - o0["profit"])), anon=r1(d[~idn2].mean()),
                                   gap=r1(d[s.quintile == 0].mean() - d[s.quintile == 4].mean()),
                                   ess=None if lev not in ("own", "platform") else round(s.ess, 1),
                                   converged=bool(s.converged), iters=int(s.iters))
    return f"{key}|{g}|{R}", out


def floor_job(args):
    key, lev, an, params = args
    s = Site(SITES[key]).set_params(**params)
    p0, pb0, idn = s.solve("ban"); o0 = s.outcomes(p0, idn)
    out = {}
    for it in (300, 1500):
        p, pb, idn2 = s.solve("floor", lev, an, pbar0=pb0, floor_iter=it, max_iter=it); o = s.outcomes(p, idn2); d = 52 * (o["cs"] - o0["cs"])
        out[str(it)] = dict(shoppers=round(float(d.mean()), 2), anon=round(float(d[~idn2].mean()), 2),
                            stores=round(float(52 * (o["profit"] - o0["profit"])), 2), converged=bool(s.converged), iters=int(s.iters))
    return f"{key}|{lev}|{an}", out


if __name__ == "__main__":
    post = json.load(open("posterior.json"))["accepted"]
    c = post[0]["params"]
    g5 = refit_gamma(c, 0.5)
    jobs = [(k, g, R, c if g == "fitted" else g5) for R in DRAWS for k in SITES for g in ("fitted", "0.5")]
    fjobs = [(k, lev, an, c) for k in SITES for lev in ("own", "full") for an in (0.1, 0.4)]
    with Pool(int(os.environ.get("ABM_WORKERS", "4"))) as pool:
        dres = dict(pool.map(draws_job, jobs, chunksize=1))
        fres = dict(pool.map(floor_job, fjobs, chunksize=1))
    json.dump(dict(draws=DRAWS, default=4096, scenarios=[f"{a}|{b}" for a, b in SCEN], by_draws=dres, floor_iters=fres, gamma5=g5),
              open("convergence.json", "w"), indent=0)
    for k in sorted(dres, key=lambda x: (x.split("|")[0], x.split("|")[1], int(x.split("|")[2]))):
        v = dres[k]
        print(k, {s: (v[s]["shoppers"], v[s]["stores"], v[s]["anon"]) for s in ("allow|own", "allow|platform", "discount|own", "floor|own")})
    for k, v in fres.items():
        print("floor", k, v)
