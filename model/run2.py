"""Run every v2 scenario for every accepted parameter set (posterior.json) in both
market areas; write data2.json with medians and 10-90% bands, plus shopper-level
detail for the best-fitting set. Money: $ per household per year (52 weeks)."""
import json, itertools, os
import numpy as np
from multiprocessing import Pool
from model2 import Site, load_sites, LEVELS

POLICIES = os.environ.get("POLS", "allow,discount").split(",")
ANON = [float(x) for x in os.environ.get("ANON", "0.1,0.4").split(",")]
ANON_ALL = [0.0, 0.1, 0.2, 0.4, 0.6]
SCEN = [("ban", None, 0.1)] + [(p, l, a) for p, l, a in itertools.product(POLICIES, LEVELS, ANON)]
SITES = load_sites()
W = 52


def r1(x):
    return None if x is None else round(float(x), 1)


def run_set(args):
    i, params, detail, only = args
    out = {}
    for key, site in SITES.items():
        if key != only:
            continue
        s = Site(site).set_params(**params)
        pb_p, pbar, idn = s.solve("ban")
        base = s.outcomes(pb_p, idn)
        for pol, lev, an in SCEN:
            if pol == "ban":
                p, pb, idn, o = pb_p, pbar, idn, base
            else:
                p, pb, idn = s.solve(pol, lev, an, pbar0=pbar)
                o = s.outcomes(p, idn)
            dcs = W * (o["cs"] - base["cs"])
            P = o["P"]
            rec = dict(dcs=dcs.mean(), dprofit=W * (o["profit"] - base["profit"]),
                       price=(P.sum(1) * o["paid"]).sum() / P.sum(), buy=o["buy"].mean(),
                       winners=(dcs > 0.5).mean(), losers=(dcs < -0.5).mean(), spread=o["spread"],
                       el_true=o["true_el"], el_naive=o["naive_el"],
                       q=[dcs[s.quintile == k].mean() for k in range(5)],
                       car=dcs[s.car].mean(), nocar=dcs[~s.car].mean(),
                       anon=dcs[~idn].mean() if (~idn).any() else 0.0, ident=dcs[idn].mean() if idn.any() else 0.0,
                       conv=bool(s.converged) if pol != "ban" else True,
                       ess=getattr(s, "ess", None) if lev in ("own", "platform") else None)
            rec["dtotal"] = rec["dcs"] + rec["dprofit"]
            if detail:
                smp = np.random.default_rng(5).choice(len(dcs), 300, replace=False)
                tr = np.zeros(len(site["tracts"])); cnt = np.zeros_like(tr)
                np.add.at(tr, s.tract, dcs); np.add.at(cnt, s.tract, 1)
                rec["detail"] = dict(paid=[r1(x) for x in o["paid"][smp]], dcs=[r1(x) for x in dcs[smp]],
                                     tract=[r1(t / c) if c else None for t, c in zip(tr, cnt)],
                                     posted=[r1(x) for x in pb])
                if pol == "ban":
                    rec["shoppers"] = dict(x=[round(float(v), 2) for v in s.x[smp]], y=[round(float(v), 2) for v in s.y[smp]],
                                           income=[r1(v) for v in s.income[smp]], car=[bool(v) for v in s.car[smp]],
                                           near=[round(float(v), 2) for v in s.d[smp, 0]],
                                           stores=[dict(x=round(float(a), 2), y=round(float(b), 2), sqft=int(q), name=st["name"])
                                                   for a, b, q, st in zip(s.sx, s.sy, s.sqft, site["stores"])],
                                           tracts=[dict(x=round((t["lon"] - site["lon"]) * 111.32 * np.cos(np.radians(site["lat"])), 2),
                                                        y=round((t["lat"] - site["lat"]) * 110.57, 2), hh=t["hh"]) for t in site["tracts"]])
            out[f"{key}|{pol}|{lev}|{an}"] = rec
    print(f"  set {i} {only} done", flush=True)
    return i, out


def band(vals):
    v = np.array([x for x in vals if x is not None], float)
    if not len(v):
        return None
    return [r1(np.percentile(v, 10)), r1(np.median(v)), r1(np.percentile(v, 90))]


if __name__ == "__main__":
    import sys
    post = json.load(open("posterior.json"))["accepted"]
    if sys.argv[1] != "merge":
        a, b = int(sys.argv[2]), int(sys.argv[3])
        jobs = [(i, r["params"], i == 0, sys.argv[1]) for i, r in enumerate(post) if a <= i < b]
        with Pool(int(os.environ.get("ABM_WORKERS", "4"))) as pool:
            part = dict(pool.map(run_set, jobs, chunksize=1))
        json.dump(part, open(f"res2_{sys.argv[1]}_{a}{os.environ.get('TAG', '')}.json", "w"))
        print("done", sys.argv[1]); sys.exit()
    res = {}
    for key in SITES:
        import glob
        for f in glob.glob(f"res2_{key}_*.json"):
          for i, d in json.load(open(f)).items():
            res.setdefault(int(i), {}).update(d)  # noqa
    keys = list(res[0].keys())
    data = dict(meta=dict(n_sets=len(post), levels=LEVELS, policies=["ban", "allow", "discount", "floor"], anon=sorted({float(k.split("|")[3]) for k in keys if "|ban|" not in k}),
                          sites={k: v["label"] for k, v in SITES.items()},
                          n_stores={k: len(v["stores"]) for k, v in SITES.items()},
                          central=post[0]["params"]), runs={})
    nconv = 0
    for k in keys:
        rs = [res[i][k] for i in res]
        nconv += sum(not r["conv"] for r in rs)
        agg = {f: band([r[f] for r in rs]) for f in ["dcs", "dprofit", "dtotal", "price", "buy", "winners", "losers",
                                                     "spread", "el_true", "el_naive", "car", "nocar", "anon", "ident"]}
        for f in ["buy", "winners", "losers", "spread"]:
            agg[f] = [round(float(np.percentile([r[f] for r in rs], q)), 3) for q in (10, 50, 90)]
        agg["q"] = [band([r["q"][j] for r in rs]) for j in range(5)]
        ess = [r["ess"] for r in rs if r.get("ess") is not None]
        agg["ess"] = round(float(np.median(ess)), 1) if ess else None
        agg.update({f: res[0][k][f] for f in ("detail", "shoppers") if f in res[0][k]})
        data["runs"][k] = agg
    json.dump(data, open("data2.json", "w"), separators=(",", ":"))
    print("runs", len(keys), "sets", len(res), "not converged", nconv)
    for k in keys:
        a = data["runs"][k]
        print(f"{k:38s} shop {a['dcs']} stores {a['dprofit']} q1 {a['q'][0][1]} q5 {a['q'][4][1]} nocar {a['nocar'][1]} car {a['car'][1]} anon {a['anon'][1]} naive {a['el_naive'] and a['el_naive'][1]} ess {a['ess']}")
