"""Run every scenario the page offers and write data.json.

Grid: stores (1-4) x data quality (0.2-1) x data access (all stores / one leader)
x what the data reveals (value and loyalty / value only) x share of shoppers who
block tracking once prices carry a label (0-60%). Each is compared with the ban
(one price per store) for the same number of stores. Money is $ per year for a
household spending about $100 a week on groceries (52 baskets).
"""
import json, os, sys, time, itertools
import numpy as np
from model import Market

KW = json.load(open("params.json"))
STORES = [1, 2, 3, 4]
QUALITY = [0.2, 0.4, 0.6, 0.8, 1.0]
ACCESS = ["equal", "leader"]
REVEALS = ["both", "value"]
OPTOUT = [0.0, 0.2, 0.4, 0.6]
WEEKS = 52
N_SAMPLE = 260


def r1(x):
    return None if x is None else round(float(x), 1)


def summarize(m, p, base):
    o = m.outcomes(p)
    w = o["buy"]
    dcs = WEEKS * (o["cs"] - base["cs"])
    q = m.quintile
    paid = o["paid"]
    p0 = p[:, 0]
    med = np.median(p0)
    out = dict(
        price=r1((paid * w).sum() / w.sum()),
        buy=round(float(w.mean()), 3),
        dcs=r1(dcs.mean()),
        dprofit=r1(WEEKS * (o["profit"].sum() - base["profit"].sum())),
        dtotal=r1(dcs.mean() + WEEKS * (o["profit"].sum() - base["profit"].sum())),
        winners=round(float((dcs > 0.5).mean()), 3),
        losers=round(float((dcs < -0.5).mean()), 3),
        spread=round(float((np.percentile(p0, 95) - np.percentile(p0, 5)) / med), 3),
        share0=round(float(o["share"][0]), 3),
        profit0=r1(WEEKS * o["profit"][0]),
        profit_rival=r1(WEEKS * o["profit"][1:].mean()) if m.J > 1 else None,
        el_true=round(o["true_el"], 2),
        el_naive=None if o["naive_el"] is None else round(o["naive_el"], 2),
        q_dcs=[r1(dcs[q == k].mean()) for k in range(5)],
        q_price=[r1((paid * w)[q == k].sum() / w[q == k].sum()) for k in range(5)],
        sample_paid=[r1(x) for x in paid[m.sample]],
        sample_dcs=[r1(x) for x in dcs[m.sample]],
        converged=bool(m.converged),
    )
    return out, o, dcs


def market(J):
    m = Market(J, **KW)
    m.sample = np.sort(np.random.default_rng(3).choice(m.N, N_SAMPLE, replace=False))
    pb = m.solve("ban")
    return m, pb, m.outcomes(pb)


def run_base(J):
    m, pb, base = market(J)
    ban, _, _ = summarize(m, pb, base)
    srt = np.sort(m.b, 1)
    loyal = srt[:, -1] - (srt[:, -2] if J > 1 else 0)
    return dict(ban=ban, shoppers=dict(
        value=[r1(x) for x in m.v[m.sample]], loyalty=[r1(x) for x in loyal[m.sample]],
        quintile=[int(x) for x in m.quintile[m.sample]]))


def run_chunk(J, acc, rv):
    m, pb, base = market(J)
    runs = {}
    for q, oo in itertools.product(QUALITY, OPTOUT):
        p = m.solve("disclose" if oo > 0 else "allow", q, access=acc, optout=oo, reveals=rv)
        s, o, dcs = summarize(m, p, base)
        if oo > 0:
            blk = m.optout_u < oo
            s["dcs_blockers"] = r1(dcs[blk].mean())
            s["dcs_others"] = r1(dcs[~blk].mean())
        runs[f"{q}|{acc}|{rv}|{oo}"] = s
    return runs


def main(argv):
    """python run.py J ACCESS REVEALS  -> one chunk;  python run.py merge -> data.json"""
    os.makedirs("parts", exist_ok=True)
    if argv[0] == "merge":
        data = dict(meta=dict(params=KW, weeks=WEEKS, quality=QUALITY, optout=OPTOUT,
                              stores=STORES, access=ACCESS, reveals=REVEALS), stores={})
        for J in STORES:
            blk = json.load(open(f"parts/{J}_base.json"))
            blk["runs"] = {}
            for acc, rv in itertools.product(ACCESS, REVEALS):
                blk["runs"].update(json.load(open(f"parts/{J}_{acc}_{rv}.json")))
            bad = [k for k, v in blk["runs"].items() if not v["converged"]] + ([] if blk["ban"]["converged"] else ["ban"])
            print(f"stores={J}: {len(blk['runs'])} runs, not converged: {bad}")
            data["stores"][str(J)] = blk
        json.dump(data, open("data.json", "w"), separators=(",", ":"))
        print("wrote data.json")
        return
    J = int(argv[0])
    t0 = time.time()
    if not os.path.exists(f"parts/{J}_base.json"):
        json.dump(run_base(J), open(f"parts/{J}_base.json", "w"))
    acc, rv = argv[1], argv[2]
    json.dump(run_chunk(J, acc, rv), open(f"parts/{J}_{acc}_{rv}.json", "w"))
    print(f"stores={J} {acc} {rv}: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
