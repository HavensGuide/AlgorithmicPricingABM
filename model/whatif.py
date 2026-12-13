"""What-if runs for the model's decisive unknown: how fast price sensitivity falls
with income (gamma). For each gamma, refit the best-fitting parameter set so the ban
still matches the price and market-share targets, then run every scenario in both
neighborhoods. Writes whatif.json (single best-fitting version, no bands)."""
import json, os, itertools
import numpy as np
from multiprocessing import Pool
from model2 import Site, load_sites, LEVELS
from robust2 import refit_gamma
from run2 import ANON_ALL

GAMMAS = [0.15, 0.3, 0.5]
SITES = load_sites()
r1 = lambda x: round(float(x), 1)


def job(args):
    g, key = args
    post = json.load(open("posterior.json"))["accepted"]
    params = refit_gamma(post[0]["params"], g)
    s = Site(SITES[key]).set_params(**params)
    p0, pb, idn = s.solve("ban"); base = s.outcomes(p0, idn)
    smp = np.random.default_rng(5).choice(s.A.shape[0], 300, replace=False)[:150]
    out = {}
    for pol, lev, an in [("ban", None, 0.1)] + list(itertools.product(["allow", "discount"], LEVELS, ANON_ALL)) + list(itertools.product(["floor"], LEVELS, [0.1, 0.4])):
        if pol == "ban":
            p, o, idn2 = p0, base, idn
        else:
            p, _, idn2 = s.solve(pol, lev, an, pbar0=pb); o = s.outcomes(p, idn2)
        d = 52 * (o["cs"] - base["cs"]); P = o["P"]
        tr = np.zeros(len(SITES[key]["tracts"])); cnt = np.zeros_like(tr)
        np.add.at(tr, s.tract, d); np.add.at(cnt, s.tract, 1)
        out[f"{key}|{pol}|{lev}|{an}"] = dict(
            dcs=r1(d.mean()), dprofit=r1(52 * (o["profit"] - base["profit"])), price=r1((P.sum(1) * o["paid"]).sum() / P.sum()),
            buy=round(float(o["buy"].mean()), 3), spread=round(o["spread"], 3), q=[r1(d[s.quintile == k].mean()) for k in range(5)],
            car=r1(d[s.car].mean()), nocar=r1(d[~s.car].mean()), anon=r1(d[~idn2].mean()) if (~idn2).any() else 0.0,
            el_true=round(o["true_el"], 2), el_naive=None if o["naive_el"] is None else round(o["naive_el"], 2),
            detail=dict(paid=[r1(x) for x in o["paid"][smp]], dcs=[r1(x) for x in d[smp]],
                        tract=[r1(t / c) if c else None for t, c in zip(tr, cnt)]))
    return str(g), params, out


if __name__ == "__main__":
    with Pool(int(os.environ.get("ABM_WORKERS", "4"))) as pool:
        res = pool.map(job, [(g, k) for g in GAMMAS for k in SITES], chunksize=1)
    W = {}
    for g, params, out in res:
        W.setdefault(g, dict(params=params, runs={}))["runs"].update(out)
    json.dump(W, open("whatif.json", "w"), separators=(",", ":"))
    for g in W:
        r = W[g]["runs"]
        print(g, {k: round(v, 3) for k, v in W[g]["params"].items() if k in ("alpha0", "gamma", "v0")},
              "EH platform", r["east_harlem|allow|platform|0.1"]["dcs"], "HP platform", r["hunts_point|allow|platform|0.1"]["dcs"],
              "EH full q1/q5", r["east_harlem|allow|full|0.1"]["q"][0], r["east_harlem|allow|full|0.1"]["q"][4])
