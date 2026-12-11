"""Approximate Bayesian computation (ABC) for model v2.

Draw parameters from wide priors, solve the ban equilibrium in both market areas,
compare simulated statistics with empirical targets, keep the closest draws, then
a second round perturbs the survivors (ABC-SMC, two rounds). Writes posterior.json.

Targets (tolerance reflects how well a national statistic fits these neighborhoods):
  price    $100 basket at $75 cost (25% gross margin, near supermarket norms)
  inside   68% of weekly baskets bought at full-service stores (ERS: supermarkets take
           65-71% of at-home food spending across income groups)
  bypass   1.7 = distance to primary store / distance to nearest store (FoodAPS:
           SNAP households 3.36 vs 1.96 miles)
  inc_gap  +5.4 points, share at supermarkets, income $100k+ vs under $12k-15k (ERS)
  car_gap  -11 points, low-income households without vs with a car (ERS FoodAPS:
           74% vs 85% visit a large grocer in a typical week)
Usage: python calibrate2.py ROUND  (1 then 2)
"""
import json, sys
import numpy as np
from scipy.stats import qmc
from multiprocessing import Pool
from model2 import Site, load_sites

TARGET = dict(price=100.0, inside=0.68, bypass=1.7, inc_gap=0.054, car_gap=-0.11)
TOL = dict(price=2.0, inside=0.04, bypass=0.35, inc_gap=0.04, car_gap=0.06)
PRIOR = dict(alpha0=(np.log(0.02), np.log(0.3)), gamma=(0.0, 1.0), v_off=(-4.0, 4.0), v_sd=(0.2, 3.0),
             tau_car=(np.log(0.05), np.log(2.0)), walk_ratio=(1.5, 8.0), delta=(0.0, 1.2), xi_sd=(0.0, 3.0))
LOG = {"alpha0", "tau_car"}
N_KEEP = 32
_sites = None


def to_params(z):
    p = {k: (float(np.exp(v)) if k in LOG else float(v)) for k, v in zip(PRIOR, z)}
    p["v0"] = p["alpha0"] * 100 + p.pop("v_off")      # basket value relative to price disutility
    return p


def evaluate(z):
    global _sites
    if _sites is None:
        _sites = [Site(s, n_households=800, n_draws=8) for s in load_sites().values()]
    p = to_params(z)
    ms = []
    for s in _sites:
        s.set_params(**p)
        pr, pb, idn = s.solve("ban", max_iter=300)
        ms.append(s.moments(s.outcomes(pr, idn)))
    m = {k: float(np.mean([x[k] for x in ms])) for k in TARGET}
    dist = float(np.sqrt(np.mean([((m[k] - TARGET[k]) / TOL[k]) ** 2 for k in TARGET])))
    return dict(z=[float(v) for v in z], params=p, moments=m, dist=dist)


if __name__ == "__main__":
    rnd = int(sys.argv[1])
    lo, hi = np.array([v[0] for v in PRIOR.values()]), np.array([v[1] for v in PRIOR.values()])
    if rnd == 1:
        Z = qmc.scale(qmc.Sobol(len(PRIOR), seed=1).random(2048), lo, hi)
    else:
        prev = json.load(open("abc_round1.json"))
        keep = np.array([r["z"] for r in sorted(prev, key=lambda r: r["dist"])[:64]])
        sd = keep.std(0) * 0.5
        rng = np.random.default_rng(2)
        Z = keep[rng.integers(0, len(keep), 1536)] + rng.normal(0, 1, (1536, len(PRIOR))) * sd
        Z = Z[((Z >= lo) & (Z <= hi)).all(1)]
    with Pool(4) as pool:
        res = pool.map(evaluate, list(Z), chunksize=16)
    json.dump(res, open(f"abc_round{rnd}.json", "w"))
    best = sorted(res, key=lambda r: r["dist"])
    print(f"round {rnd}: {len(res)} draws; best distances", [round(r["dist"], 2) for r in best[:5]], "keep-th", round(best[N_KEEP - 1]["dist"], 2))
    print("best moments", {k: round(v, 3) for k, v in best[0]["moments"].items()})
    if rnd == 2:
        allr = sorted(json.load(open("abc_round1.json")) + res, key=lambda r: r["dist"])[:N_KEEP]
        json.dump(dict(target=TARGET, tol=TOL, prior={k: list(v) for k, v in PRIOR.items()}, log=sorted(LOG), accepted=allr),
                  open("posterior.json", "w"), indent=1)
        P = np.array([[r["params"][k] for k in allr[0]["params"]] for r in allr])
        for k, col in zip(allr[0]["params"], P.T):
            print(f"  {k:10s} median {np.median(col):7.3f}  10-90% [{np.percentile(col,10):.3f}, {np.percentile(col,90):.3f}]")
        M = {k: [r["moments"][k] for r in allr] for k in TARGET}
        print("  fitted moments (median):", {k: round(float(np.median(v)), 3) for k, v in M.items()})
