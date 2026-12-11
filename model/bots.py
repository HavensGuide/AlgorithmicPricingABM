"""Learning pricing bots (Q-learning, after Calvano et al., AER 2020) in the
two-store lab market (model.py with params.json).

Each store's bot sees only last period's two prices and its own profit; it knows
nothing about demand or the rival. Games:
  uniform      one price for all shoppers (personalization banned)
  segment k    a separate price for each third of shoppers by basket value
               (personalization with data on willingness to pay)
Benchmarks per game: the one-shot Nash price (competition) and the price that
maximizes the two stores' joint profit (perfect collusion), both on the same grid.
Collusion index = (profit - Nash profit) / (joint-max profit - Nash profit):
0 = competitive, 1 = perfect collusion. Writes bots.json.
"""
import json, sys
import numpy as np
from multiprocessing import Pool
from model import Market, _probs

KW = json.load(open("params.json"))
GRID, ALPHA, DELTA, BETA = 15, 0.15, 0.95, 4e-6
MAX_T, STABLE = 2_500_000, 100_000


def tables(mask, m):
    """Profit per shopper in the group for each (p1, p2) on a grid spanning Nash to joint-max."""
    c, mu = m.P["cost"], m.P["mu"]
    V = (m.v[:, None] + m.b)[mask]
    def prof(p1, p2):
        P = _probs(V - np.array([p1, p2]), mu)
        return ((p1 - c) * P[:, 0]).mean(), ((p2 - c) * P[:, 1]).mean()
    fine = np.linspace(c, c + 120, 481)
    br = lambda q: fine[np.argmax([prof(x, q)[0] for x in fine])]
    pn = c + 25.0
    for _ in range(60):
        pn = br(pn)
    pm = fine[np.argmax([sum(prof(x, x)) for x in fine])]
    lo, hi = pn - 0.1 * (pm - pn) - 1, pm + 0.1 * (pm - pn) + 1
    g = np.linspace(lo, hi, GRID)
    T = np.array([[prof(a, b) for b in g] for a in g])           # T[a1, a2] = (pi1, pi2)
    return g, T, pn, pm, sum(prof(pn, pn)) / 2, sum(prof(pm, pm)) / 2


def session(args):
    name, seed, g, T = args
    rng = np.random.default_rng(seed)
    n = GRID
    # initial Q: discounted profit against a uniformly random rival
    Q = [[[float(T[a, :, 0].mean() / (1 - DELTA)) for a in range(n)] for _ in range(n * n)],
         [[float(T[:, a, 1].mean() / (1 - DELTA)) for a in range(n)] for _ in range(n * n)]]
    P1, P2 = T[:, :, 0].tolist(), T[:, :, 1].tolist()
    s = int(rng.integers(n * n)); u = rng.random(MAX_T * 2 + 10).tolist(); ra = rng.integers(0, n, MAX_T * 2 + 10).tolist()
    greedy = lambda q: max(range(n), key=q.__getitem__)
    stable, last, k = 0, None, 0
    for t in range(MAX_T):
        eps = np.exp(-BETA * t) if t % 1000 == 0 else eps if t else 1.0
        acts = []
        for i in (0, 1):
            acts.append(ra[k] if u[k] < eps else greedy(Q[i][s])); k += 1
        a1, a2 = acts
        s2 = a1 * n + a2
        r = (P1[a1][a2], P2[a1][a2])
        for i, a in ((0, a1), (1, a2)):
            q = Q[i][s]
            q[a] += ALPHA * (r[i] + DELTA * max(Q[i][s2]) - q[a])
        s = s2
        if t % 1000 == 999:
            pol = tuple(greedy(Q[i][x]) for i in (0, 1) for x in range(n * n))
            stable = stable + 1000 if pol == last else 0
            last = pol
            if stable >= STABLE:
                break
    # play greedily from the reached state and average the cycle
    prof, price = [], []
    for _ in range(1000):
        a1, a2 = greedy(Q[0][s]), greedy(Q[1][s])
        prof.append((P1[a1][a2] + P2[a1][a2]) / 2); price.append((g[a1] + g[a2]) / 2); s = a1 * n + a2
    return name, seed, float(np.mean(prof[-200:])), float(np.mean(price[-200:])), t + 1, stable >= STABLE


if __name__ == "__main__":
    m = Market(2, **KW)
    games = {"uniform": np.ones(m.N, bool)}
    cut = np.quantile(m.v, [1 / 3, 2 / 3])
    for k, nm in enumerate(["low-value third", "middle third", "high-value third"]):
        games[nm] = (np.searchsorted(cut, m.v) == k)
    info, jobs = {}, []
    for nm, mask in games.items():
        g, T, pn, pm, prn, prm = tables(mask, m)
        info[nm] = dict(share=float(mask.mean()), nash_price=pn, joint_price=pm, nash_profit=prn, joint_profit=prm)
        jobs += [(nm, sd, g, T) for sd in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)]
    with Pool(4) as pool:
        res = pool.map(session, jobs, chunksize=1)
    out = {}
    for nm in games:
        rs = [r for r in res if r[0] == nm]
        I = info[nm]
        idx = [(r[2] - I["nash_profit"]) / (I["joint_profit"] - I["nash_profit"]) for r in rs]
        out[nm] = dict(I, collusion=[round(float(np.percentile(idx, q)), 2) for q in (10, 50, 90)],
                       price=[round(float(np.percentile([r[3] for r in rs], q)), 1) for q in (10, 50, 90)],
                       converged=sum(r[5] for r in rs), sessions=len(rs), periods=int(np.median([r[4] for r in rs])))
        print(nm, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[nm].items()})
    seg = [k for k in games if k != "uniform"]
    w = np.array([info[k]["share"] for k in seg])
    out["personalized (by thirds)"] = dict(
        nash_price=float(sum(w * [info[k]["nash_price"] for k in seg])), joint_price=float(sum(w * [info[k]["joint_price"] for k in seg])),
        price_median=float(sum(w * [out[k]["price"][1] for k in seg])),
        collusion_median=float(sum(w * [out[k]["collusion"][1] * (info[k]["joint_profit"] - info[k]["nash_profit"]) for k in seg])
                               / sum(w * [info[k]["joint_profit"] - info[k]["nash_profit"] for k in seg])))
    print("personalized", out["personalized (by thirds)"])
    json.dump(out, open("bots.json", "w"), indent=1)
