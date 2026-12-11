"""Sensitivity and robustness for model v2. Writes robust2.json.

1. Sensitivity: partial rank correlation (PRCC) between each parameter and each key
   result across the 32 accepted parameter sets (res2_*.json).
2. Structural and numerical checks on the best-fitting set: consideration set size,
   history length, stronger income effect (gamma = 0.5, refitted), more posterior
   draws, more households, other random seeds.
Usage: python robust2.py prcc | python robust2.py checks A B | python robust2.py merge
"""
import json, sys, glob
import numpy as np
from scipy.stats import rankdata
from scipy.optimize import fsolve
from multiprocessing import Pool
from model2 import Site, load_sites

SITES = load_sites()
KEYS = {"own data, shoppers": ("allow|own|0.1", "dcs"), "platform data, shoppers": ("allow|platform|0.1", "dcs"),
        "platform data, stores": ("allow|platform|0.1", "dprofit"),
        "full data, poorest minus richest": ("allow|full|0.1", "qgap"),
        "discounts only, anonymous shoppers": ("discount|own|0.1", "anon")}


def prcc(X, y):
    R = np.column_stack([rankdata(c) for c in X.T]); ry = rankdata(y)
    out = []
    for j in range(R.shape[1]):
        o = np.delete(R, j, 1); A = np.column_stack([np.ones(len(o)), o])
        rx = R[:, j] - A @ np.linalg.lstsq(A, R[:, j], rcond=None)[0]
        rr = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        out.append(float(np.corrcoef(rx, rr)[0, 1]))
    return out


def key_results(s, pb_ban, base):
    out = {}
    for name, (scen, f) in KEYS.items():
        pol, lev, an = scen.split("|")
        p, pb, idn = s.solve(pol, lev, float(an), pbar0=pb_ban)
        o = s.outcomes(p, idn); d = 52 * (o["cs"] - base["cs"])
        out[name] = {"dcs": d.mean(), "dprofit": 52 * (o["profit"] - base["profit"]),
                     "qgap": d[s.quintile == 0].mean() - d[s.quintile == 4].mean(), "anon": d[~idn].mean()}[f]
    return out


def run_config(cfg):
    name, settings, params = cfg
    res = {}
    for key, site in SITES.items():
        s = Site(site, **settings).set_params(**params)
        p, pb, idn = s.solve("ban"); base = s.outcomes(p, idn)
        res[key] = {k: round(float(v), 1) for k, v in key_results(s, pb, base).items()}
    return name, res


def refit_gamma(params, gamma):
    """Refit price sensitivity and basket value so the ban still hits price and inside targets."""
    sites = [Site(s, n_households=800, n_draws=8) for s in SITES.values()]
    def gap(x):
        p = dict(params, gamma=gamma, alpha0=float(np.exp(x[0])), v0=float(x[1]))
        m = []
        for s in sites:
            s.set_params(**p); pr, pb, idn = s.solve("ban"); m.append(s.moments(s.outcomes(pr, idn)))
        return [np.mean([z["price"] for z in m]) - 100, np.mean([z["inside"] for z in m]) - 0.68]
    x = fsolve(gap, [np.log(params["alpha0"]), params["v0"]], xtol=1e-4)
    return dict(params, gamma=gamma, alpha0=float(np.exp(x[0])), v0=float(x[1]))


if __name__ == "__main__":
    post = json.load(open("posterior.json"))["accepted"]
    c = post[0]["params"]
    if sys.argv[1] == "prcc":
        res = {}
        for f in glob.glob("res2_*_*.json"):
            for i, d in json.load(open(f)).items():
                res.setdefault(int(i), {}).update(d)
        names = list(c.keys()); X = np.array([[post[i]["params"][k] for k in names] for i in sorted(res)])
        out = {}
        for site in SITES:
            for label, (scen, f) in KEYS.items():
                r = [res[i][f"{site}|{scen}"] for i in sorted(res)]
                y = np.array([x["q"][0] - x["q"][4] if f == "qgap" else x[f] for x in r])
                out[f"{site}|{label}"] = dict(zip(names, [round(v, 2) for v in prcc(X, y)]))
        json.dump(dict(params=names, prcc=out), open("robust2_prcc.json", "w"), indent=1)
        for k, v in out.items():
            top = sorted(v.items(), key=lambda kv: -abs(kv[1]))[:3]
            print(k, top)
    elif sys.argv[1] == "checks":
        g5 = refit_gamma(c, 0.5)
        cfgs = [("baseline", {}, c), ("consider 4 nearest stores", dict(k_consider=4), c),
                ("consider 12 nearest stores", dict(k_consider=12), c), ("4 weeks of history", dict(weeks=4), c),
                ("52 weeks of history", dict(weeks=52), c), ("stronger income effect (gamma 0.5, refit)", {}, g5),
                ("256 posterior draws", dict(n_draws=256), c), ("2,000 households", dict(n_households=2000), c),
                ("seed 8", dict(seed=8), c), ("seed 9", dict(seed=9), c)]
        a, b = int(sys.argv[2]), int(sys.argv[3])
        with Pool(4) as pool:
            out = dict(pool.map(run_config, cfgs[a:b], chunksize=1))
        json.dump(dict(order=[x[0] for x in cfgs], gamma5=g5, res=out), open(f"robust2_checks_{a}.json", "w"))
        for k, v in out.items():
            print(k, v)
    else:
        P = json.load(open("robust2_prcc.json")); C = {"order": None, "res": {}}
        for f in sorted(glob.glob("robust2_checks_*.json")):
            d = json.load(open(f)); C["order"] = d["order"]; C["gamma5"] = d["gamma5"]; C["res"].update(d["res"])
        json.dump(dict(prcc=P, checks=C, keys=list(KEYS)), open("robust2.json", "w"))
        print("merged", len(C["res"]), "checks")
