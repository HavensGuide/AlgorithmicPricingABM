"""Extra analyses for the paper. Writes paper_analysis.json:
  shares   share of the 32 fitted parameter sets in which each finding holds
  macro    price paid by income fifth vs the ban, realized markup vs posted price change
  illusion biggest store's personalized (price, purchase) points and its true demand curve
  botpath  one learning session's average price over time (two-store lab market)"""
import json, os, glob, sys
import numpy as np
from multiprocessing import Pool
from model2 import Site, load_sites, _probs

SITES = load_sites()
post = json.load(open("posterior.json"))["accepted"]
SCEN = [("allow", "own"), ("allow", "platform"), ("allow", "full"), ("discount", "own"), ("discount", "full")]


def shares():
    res = {}
    for f in glob.glob("res2_*_*.json"):
        for i, d in json.load(open(f)).items():
            res.setdefault(int(i), {}).update(d)
    F = [("Address-only pricing moves the average shopper by less than $5 a year", lambda r, s: abs(r[f"{s}|allow|neighborhood|0.1"]["dcs"]) < 5),
         ("Stores' own purchase histories leave the average shopper better off", lambda r, s: r[f"{s}|allow|own|0.1"]["dcs"] > 0),
         ("Platform data leaves the average shopper better off", lambda r, s: r[f"{s}|allow|platform|0.1"]["dcs"] > 0),
         ("Own purchase histories lower store profits", lambda r, s: r[f"{s}|allow|own|0.1"]["dprofit"] < 0),
         ("With full data the poorest fifth gains more than the richest", lambda r, s: r[f"{s}|allow|full|0.1"]["q"][0] > r[f"{s}|allow|full|0.1"]["q"][4]),
         ("Discounts only makes anonymous shoppers worse off (own histories)", lambda r, s: r[f"{s}|discount|own|0.1"]["anon"] < 0),
         ("Discounts only narrows the poorest-richest gap under full data", lambda r, s: (r[f"{s}|discount|full|0.1"]["q"][0] - r[f"{s}|discount|full|0.1"]["q"][4]) < (r[f"{s}|allow|full|0.1"]["q"][0] - r[f"{s}|allow|full|0.1"]["q"][4])),
         ("Demand estimated from personalized sales slopes upward", lambda r, s: (r[f"{s}|allow|own|0.1"]["el_naive"] or 0) > 0)]
    return [dict(finding=n, **{s: round(float(np.mean([f(res[i], s) for i in res])), 3) for s in SITES}) for n, f in F]


def macro_one(args):
    i, key = args
    s = Site(SITES[key]).set_params(**post[i]["params"])
    c = s.S["cost"]
    p0, pb0, idn = s.solve("ban"); o0 = s.outcomes(p0, idn)
    def stats(p, o):
        P = o["P"]; w = P.sum(1)
        paid_q = [float((P[s.quintile == k] * p[s.quintile == k]).sum() / P[s.quintile == k].sum()) for k in range(5)]
        mk = float(((p - c) * P).sum() / (p * P).sum())
        return paid_q, mk, float((p * P).sum() / P.sum())
    q0, mk0, avg0 = stats(p0, o0)
    out = {}
    for pol, lev in SCEN:
        p, pb, idn2 = s.solve(pol, lev, 0.1, pbar0=pb0); o = s.outcomes(p, idn2)
        q1, mk1, avg1 = stats(p, o)
        out[f"{pol}|{lev}"] = dict(paid_q=[100 * (b / a - 1) for a, b in zip(q0, q1)], markup=[mk0, mk1],
                                   posted=100 * (pb.mean() / pb0.mean() - 1), paid=100 * (avg1 / avg0 - 1))
    return key, i, out


def illusion():
    s = Site(SITES["east_harlem"]).set_params(**post[0]["params"])
    p0, pb0, _ = s.solve("ban")
    p, pb, idn = s.solve("allow", "platform", 0.1, pbar0=pb0)
    o = s.outcomes(p, idn); j = o["big"]
    hit = (s.idx == j) & idn[:, None]
    rows, ks = np.nonzero(hit)
    rng = np.random.default_rng(1); pick = rng.choice(len(rows), min(300, len(rows)), replace=False)
    pts = [[round(float(p[r, k]), 2), round(float(o["P"][r, k]), 4)] for r, k in zip(rows[pick], ks[pick])]
    curve = []
    for d in np.linspace(-12, 12, 25):
        q = p.copy(); q[hit] += d
        P = _probs(s.A - s.alpha * q)
        curve.append([round(float(q[hit].mean()), 2), round(float(P[hit].mean()), 4)])
    return dict(points=pts, curve=curve, store=SITES["east_harlem"]["stores"][j]["name"])


def botpath():
    from bots import Market, KW, tables, GRID, ALPHA, DELTA, BETA
    m = Market(2, **KW); g, T, pn, pm, prn, prm = tables(np.ones(m.N, bool), m)
    rng = np.random.default_rng(3); n = GRID
    Q = [[[float(T[a, :, 0].mean() / (1 - DELTA)) for a in range(n)] for _ in range(n * n)],
         [[float(T[:, a, 1].mean() / (1 - DELTA)) for a in range(n)] for _ in range(n * n)]]
    P1, P2 = T[:, :, 0].tolist(), T[:, :, 1].tolist(); s = int(rng.integers(n * n)); path, acc = [], []
    greedy = lambda q: max(range(n), key=q.__getitem__)
    for t in range(2_000_000):
        eps = np.exp(-BETA * t) if t % 1000 == 0 else eps
        a = [(int(rng.integers(n)) if rng.random() < eps else greedy(Q[i][s])) for i in (0, 1)]
        s2 = a[0] * n + a[1]; r = (P1[a[0]][a[1]], P2[a[0]][a[1]])
        for i in (0, 1):
            q = Q[i][s]; q[a[i]] += ALPHA * (r[i] + DELTA * max(Q[i][s2]) - q[a[i]])
        s = s2; acc.append((g[a[0]] + g[a[1]]) / 2)
        if t % 25000 == 24999:
            path.append([t + 1, round(float(np.mean(acc)), 2)]); acc = []
    return dict(path=path, nash=float(pn), joint=float(pm))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "macro":
        with Pool(int(os.environ.get("ABM_WORKERS", "4"))) as pool:
            res = pool.map(macro_one, [(i, k) for i in range(len(post)) for k in SITES], chunksize=2)
        M = {}
        for key, i, out in res:
            for sc, v in out.items():
                M.setdefault(f"{key}|{sc}", []).append(v)
        agg = {}
        for k, vs in M.items():
            med = lambda f: [round(float(np.percentile([v[f][j] for v in vs], q)), 2) for q in (10, 50, 90)]
            agg[k] = dict(paid_q=[[round(float(np.percentile([v["paid_q"][j] for v in vs], q)), 2) for q in (10, 50, 90)] for j in range(5)],
                          markup_ban=round(float(np.median([v["markup"][0] for v in vs])), 4), markup=round(float(np.median([v["markup"][1] for v in vs])), 4),
                          posted=[round(float(np.percentile([v["posted"] for v in vs], q)), 2) for q in (10, 50, 90)],
                          paid=[round(float(np.percentile([v["paid"] for v in vs], q)), 2) for q in (10, 50, 90)])
        json.dump(agg, open("paper_macro.json", "w"), indent=0)
        for k, v in agg.items():
            print(k, "paid by fifth %", [x[1] for x in v["paid_q"]], "markup", v["markup_ban"], "->", v["markup"], "posted", v["posted"][1], "paid", v["paid"][1])
    else:
        out = dict(shares=shares(), illusion=illusion(), botpath=botpath())
        json.dump(out, open("paper_other.json", "w"))
        for r in out["shares"]:
            print(r)
        print("illusion store", out["illusion"]["store"], "curve ends", out["illusion"]["curve"][0], out["illusion"]["curve"][-1])
        print("botpath", out["botpath"]["path"][:3], out["botpath"]["path"][-3:], out["botpath"]["nash"], out["botpath"]["joint"])
