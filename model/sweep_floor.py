"""How tight must the anonymity floor be? Best-fitting version, both neighborhoods, 10% anonymous:
vary the share of each store's sales that may be discounted (1.0 = discounts only, no floor)."""
import json, os, numpy as np
from multiprocessing import Pool
from model2 import Site, load_sites
SITES = load_sites(); post = json.load(open("posterior.json"))["accepted"]
SHARES = [0.1, 0.25, 0.5, 0.75, 1.0]

def job(args):
    key, lev = args
    s = Site(SITES[key]).set_params(**post[0]["params"]); p0, pb0, idn = s.solve("ban"); o0 = s.outcomes(p0, idn)
    out = []
    for f in SHARES:
        pol = "discount" if f >= 1 else "floor"
        p, pb, idn2 = s.solve(pol, lev, 0.1, pbar0=pb0, disc_share=f); o = s.outcomes(p, idn2); d = 52 * (o["cs"] - o0["cs"])
        out.append(dict(share=f, anon=round(float(d[~idn2].mean()), 1), ident=round(float(d[idn2].mean()), 1), shoppers=round(float(d.mean()), 1),
                        stores=round(float(52 * (o["profit"] - o0["profit"])), 1), posted=round(float(100 * (pb.mean() / pb0.mean() - 1)), 2),
                        q1=round(float(d[s.quintile == 0].mean()), 1), q5=round(float(d[s.quintile == 4].mean()), 1)))
    return f"{key}|{lev}", out

if __name__ == "__main__":
    with Pool(int(os.environ.get("ABM_WORKERS", "4"))) as pool:
        res = dict(pool.map(job, [(k, l) for k in SITES for l in ("own", "full")]))
    json.dump(res, open("sweep_floor.json", "w"), indent=0)
    for k, v in res.items():
        print(k); [print("  ", r) for r in v]
