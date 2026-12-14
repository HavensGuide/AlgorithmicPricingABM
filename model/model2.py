"""Model v2: personalized grocery pricing on real New York geography.

Households are drawn from each census tract's ACS income distribution (B19001)
and car ownership (B08201) and placed in their tract. Each considers its K nearest
full-service grocery stores (NYS Retail Food Stores) or shops elsewhere. Utility
of a weekly trip to store j:

    U_ij = v_i + xi_ij + delta * log(sqft_j / 20000) - tau_i * km_ij - alpha_i * p_ij + logit noise
    xi_ij ~ N(0, xi_sd): the household's lasting taste for store j (assortment, staff,
    habit); stores never see it directly, only through purchase histories
    alpha_i = alpha0 * (income_i / 40k) ** -gamma      (price sensitivity falls with income)
    tau_i   = tau_car, or tau_car * walk_ratio without a car

What stores know about a household is a ladder, not a dial:
    neighborhood  its address: tract income mix and car share, exact distance
    own           plus its own 26-week purchase history at that store (visit counts)
    platform      plus its full purchase history across every store (an Instacart)
    full          its income, car and basket value exactly
Stores update beliefs from histories by Bayes' rule (importance weights on a
shared Sobol set of draws from the tract prior). Histories are generated under
the ban, so what data reveals emerges from shopping behaviour.

A share of households is anonymous (no loyalty card, app or tracking): they pay
the store's posted price. Policies: 'ban' (one posted price per store), 'allow'
(personal prices for identified shoppers), 'discount' (personal prices may not
exceed the store's posted price). Prices are a Nash equilibrium: damped Jacobi
iteration with Newton steps on each store's first-order conditions.
"""
import json, os
import numpy as np
from scipy.stats import norm, qmc

# The stores' beliefs are the heavy part: for every identified household, every prior draw
# and every store. With Numba these run as fused, multithreaded loops that rebuild each
# draw's utility on the fly (no households x draws x stores array of utilities is stored);
# otherwise the same arithmetic runs in NumPy, in blocks of households.
if os.environ.get("ABM_THREADS"):                 # threads per process (set before importing Numba,
    os.environ.setdefault("NUMBA_NUM_THREADS", os.environ["ABM_THREADS"])   # so worker pools can fork safely)
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
try:
    import numba as nb
    NUMBA = os.environ.get("ABM_NUMBA", "1") != "0"
except ImportError:
    NUMBA = False
CHUNK = 128   # households per block on the NumPy path

if NUMBA:
    @nb.njit(parallel=True, cache=True, fastmath=False)
    def _nb_weights(v, tau, a, dl, d, zx, xs, pk, nn, T, own):
        N, R = v.shape; K = dl.shape[1]; Kw = K if own else 1
        W = np.empty((N, R, Kw)); ess = np.empty((N, Kw))
        for i in nb.prange(N):
            V = np.empty(K); e = np.empty(K)
            for r in range(R):
                m = 0.0
                for k in range(K):
                    V[k] = (v[i, r] + dl[i, k] - tau[i, r] * d[i, k] + xs * zx[r, k]) - a[i, r] * pk[i, k]
                    if V[k] > m:
                        m = V[k]
                den = np.exp(-m)
                for k in range(K):
                    e[k] = np.exp(V[k] - m); den += e[k]
                if own:
                    for k in range(K):
                        P = e[k] / den
                        W[i, r, k] = nn[i, k] * np.log(P + 1e-12) + (T - nn[i, k]) * np.log(1 - P + 1e-12)
                else:
                    s = 0.0; P0 = 1.0
                    for k in range(K):
                        P = e[k] / den; P0 -= P
                        s += nn[i, k] * np.log(P + 1e-12)
                    W[i, r, 0] = s + nn[i, K] * np.log(P0 + 1e-12)
            for k in range(Kw):
                mx = -np.inf
                for r in range(R):
                    if W[i, r, k] > mx:
                        mx = W[i, r, k]
                tot = 0.0
                for r in range(R):
                    W[i, r, k] = np.exp(W[i, r, k] - mx); tot += W[i, r, k]
                s2 = 0.0
                for r in range(R):
                    W[i, r, k] /= tot; s2 += W[i, r, k] * W[i, r, k]
                ess[i, k] = 1.0 / s2
        return W, ess

    @nb.njit(parallel=True, cache=True, fastmath=False)
    def _nb_moments(v, tau, a, dl, d, zx, xs, ids, pi, W, wmode):
        n, K = pi.shape; R = v.shape[1]
        EP = np.zeros((n, K)); EaQ = np.zeros((n, K)); E3 = np.zeros((n, K))
        for j in nb.prange(n):
            i = ids[j]
            V = np.empty(K); e = np.empty(K)
            for r in range(R):
                ar = a[i, r]; m = 0.0
                for k in range(K):
                    V[k] = (v[i, r] + dl[i, k] - tau[i, r] * d[i, k] + xs * zx[r, k]) - ar * pi[j, k]
                    if V[k] > m:
                        m = V[k]
                den = np.exp(-m)
                for k in range(K):
                    e[k] = np.exp(V[k] - m); den += e[k]
                for k in range(K):
                    if wmode == 0:
                        w = 1.0 / R
                    elif wmode == 1:
                        w = W[i, r, k]
                    else:
                        w = W[i, r, 0]
                    P = e[k] / den; q1 = P * (1 - P)
                    EP[j, k] += w * P; EaQ[j, k] += w * ar * q1; E3[j, k] += w * ar * ar * q1 * (1 - 2 * P)
        return EP, EaQ, E3

HERE = os.path.dirname(os.path.abspath(__file__))
BR_LO = np.array([0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100, 125, 150, 200.])
BR_HI = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100, 125, 150, 200, 400.])
PARAMS = dict(alpha0=0.1, gamma=0.3, v0=8.0, v_sd=1.0, tau_car=0.3, walk_ratio=4.0, delta=0.4, xi_sd=0.5)
SETTINGS = dict(n_households=1000, n_draws=4096, k_consider=8, cost=75.0, weeks=26, seed=7)
LEVELS = ["neighborhood", "own", "platform", "full"]


def load_sites():
    return json.load(open(os.path.join(HERE, "..", "data", "sites.json")))["sites"]


def _income(cdf, u):
    """Inverse CDF of piecewise-uniform bracket distribution. cdf (..., 16), u (...)."""
    k = np.minimum((u[..., None] > cdf).sum(-1), 15)
    lo_c = np.where(k > 0, np.take_along_axis(cdf, np.maximum(k - 1, 0)[..., None], -1)[..., 0], 0.0)
    hi_c = np.take_along_axis(cdf, k[..., None], -1)[..., 0]
    pos = np.clip((u - lo_c) / np.maximum(hi_c - lo_c, 1e-9), 0, 1)
    return BR_LO[k] + pos * (BR_HI[k] - BR_LO[k])


def _probs(V):
    """Logit probabilities with an outside option of utility 0. V[..., K]."""
    m = np.maximum(V.max(-1, keepdims=True), 0.0)
    e = np.exp(V - m)
    return e / (np.exp(-m) + e.sum(-1, keepdims=True))


class Site:
    def __init__(self, site, **settings):
        S = self.S = {**SETTINGS, **settings}
        rng = np.random.default_rng(S["seed"])
        N, R = S["n_households"], S["n_draws"]
        tr, st = site["tracts"], site["stores"]
        lat0, lon0 = site["lat"], site["lon"]
        kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
        tx = np.array([(t["lon"] - lon0) * kx for t in tr]); ty = np.array([(t["lat"] - lat0) * ky for t in tr])
        hh = np.array([t["hh"] for t in tr], float)
        ti = rng.choice(len(tr), N, p=hh / hh.sum())
        self.tract = ti
        self.x = tx[ti] + rng.normal(0, 0.15, N); self.y = ty[ti] + rng.normal(0, 0.15, N)
        self.sx = np.array([(s["lon"] - lon0) * kx for s in st]); self.sy = np.array([(s["lat"] - lat0) * ky for s in st])
        self.sqft = np.array([s["sqft"] for s in st]); self.J = J = len(st)
        D = np.hypot(self.x[:, None] - self.sx[None], self.y[:, None] - self.sy[None])
        K = min(S["k_consider"], J)
        self.idx = np.argsort(D, 1)[:, :K]
        self.d = np.take_along_axis(D, self.idx, 1)
        cdf_t = np.cumsum(np.array([t["brackets"] for t in tr], float), 1)
        cdf_t = cdf_t / cdf_t[:, -1:]
        cdf = cdf_t[ti]
        nocar = np.array([t["nocar"] for t in tr])[ti]
        u = rng.random((N, 3))
        self.income = _income(cdf, u[:, 0]); self.car = u[:, 1] >= nocar; self.zv = norm.ppf(u[:, 2])
        self.zxi = rng.standard_normal((N, K))
        ud = qmc.Sobol(3 + K, scramble=True, seed=S["seed"]).random(R)      # shared prior draws
        zx = norm.ppf(ud[:, 3:]); zx = (zx - zx.mean(0)) / zx.std(0)
        self.zx = np.ascontiguousarray(zx)
        # income draws depend on the household only through its tract: compute per tract, then index
        inc_t = _income(np.repeat(cdf_t[:, None, :], R, 1), np.broadcast_to(ud[:, 0], (len(tr), R)))
        self.inc_d = inc_t[ti]
        self.car_d = ud[None, :, 1] >= nocar[:, None]
        self.zv_d = np.broadcast_to(norm.ppf(ud[:, 2]), (N, R))
        self.anon_u = rng.random(N)
        self.trip_u = rng.random((N, S["weeks"]))
        q = np.quantile(self.income, [.2, .4, .6, .8]); self.quintile = np.searchsorted(q, self.income)

    def set_params(self, **p):
        P = self.P = {**PARAMS, **p}
        dl = P["delta"] * np.log(self.sqft / 20000.0)[self.idx]               # (N,K)
        def build(inc, car, zv):
            a = P["alpha0"] * np.clip(inc / 40.0, 0.125, None) ** -P["gamma"]
            tau = np.where(car, P["tau_car"], P["tau_car"] * P["walk_ratio"])
            v = P["v0"] + P["v_sd"] * zv
            return a, v, tau
        a, v, tau = build(self.income, self.car, self.zv)
        self.alpha = a[:, None]; self.A = v[:, None] + dl - tau[:, None] * self.d + P["xi_sd"] * self.zxi
        a, v, tau = build(self.inc_d, self.car_d, self.zv_d)
        # draw r's utility for household i at store k is v + dl - tau * d + xi_sd * zx (built on the fly)
        self.a_d, self.v_d, self.tau_d = (np.ascontiguousarray(x, dtype=float) for x in (a, v, tau))
        self.dl = np.ascontiguousarray(dl)
        self._hist = None
        return self

    # ---------------- beliefs ----------------
    def history(self, pbar):
        """Visit counts over `weeks` trips under posted prices pbar. (N, K+1), last col = elsewhere."""
        P = _probs(self.A - self.alpha * pbar[self.idx])
        cum = np.cumsum(np.concatenate([P, 1 - P.sum(1, keepdims=True)], 1), 1)
        ch = (self.trip_u[:, :, None] > cum[:, None, :]).sum(-1)              # (N, weeks)
        n = np.zeros((self.A.shape[0], P.shape[1] + 1))
        np.add.at(n, (np.repeat(np.arange(len(ch)), ch.shape[1]), np.minimum(ch.ravel(), P.shape[1])), 1)
        return n

    def _A_block(self, sl):
        """Utilities of the prior draws for a block of households: (n, R, K)."""
        return (self.v_d[sl][..., None] + self.dl[sl][:, None, :] - self.tau_d[sl][..., None] * self.d[sl][:, None, :]
                + self.P["xi_sd"] * self.zx[None])

    def beliefs(self, level, pbar):
        """The stores' view of each household: (level, weights). Weights are importance weights on
        the shared prior draws, (N, R, K) for own histories (one set per store), (N, R, 1) for
        platform data, None for address only (uniform) and full data (no uncertainty)."""
        if level in ("full", "neighborhood"):
            return level, None
        n = self.history(pbar).astype(float)
        T = float(self.S["weeks"]); own = level == "own"
        pk = np.ascontiguousarray(pbar[self.idx], dtype=float)
        if NUMBA:
            W, ess = _nb_weights(self.v_d, self.tau_d, self.a_d, self.dl, self.d, self.zx, float(self.P["xi_sd"]), pk, n, T, own)
        else:
            N, R = self.v_d.shape
            W = np.empty((N, R, self.A.shape[1] if own else 1)); ess = []
            for s in range(0, N, CHUNK):
                sl = slice(s, s + CHUNK)
                Pr = _probs(self._A_block(sl) - self.a_d[sl][..., None] * pk[sl][:, None, :])
                if own:      # store k sees only how often household i came to it
                    lw = n[sl, None, :-1] * np.log(Pr + 1e-12) + (T - n[sl, None, :-1]) * np.log(1 - Pr + 1e-12)
                else:        # platform sees every trip
                    P0 = 1 - Pr.sum(-1, keepdims=True)
                    lw = (n[sl, None, :-1] * np.log(Pr + 1e-12)).sum(-1, keepdims=True) + n[sl, None, -1:] * np.log(P0 + 1e-12)
                w = np.exp(lw - lw.max(1, keepdims=True)); w = w / w.sum(1, keepdims=True)
                W[sl] = w; ess.append(1.0 / (w ** 2).sum(1))
            ess = np.concatenate(ess)
        self.ess = float(np.median(ess))     # effective number of draws behind beliefs
        return level, W

    def _moments(self, B, ids, pi):
        """Belief-weighted E[P], E[alpha P(1-P)] and E[alpha^2 P(1-P)(1-2P)] at personal prices pi
        for identified households ids."""
        level, W = B
        if level == "full":
            Pd = _probs(self.A[ids] - self.alpha[ids] * pi); q1 = Pd * (1 - Pd); al = self.alpha[ids]
            return Pd, al * q1, al * al * q1 * (1 - 2 * Pd)
        pi = np.ascontiguousarray(pi, dtype=float)
        if NUMBA:
            wmode = 0 if W is None else (1 if W.shape[2] > 1 else 2)
            Wa = np.ones((1, 1, 1)) if W is None else W
            return _nb_moments(self.v_d, self.tau_d, self.a_d, self.dl, self.d, self.zx, float(self.P["xi_sd"]),
                               ids.astype(np.int64), pi, Wa, wmode)
        R = self.v_d.shape[1]; n, K = pi.shape
        EP = np.empty((n, K)); EaQ = np.empty((n, K)); E3 = np.empty((n, K))
        for s in range(0, n, CHUNK):
            sl = slice(s, s + CHUNK); r = ids[sl]
            a = self.a_d[r][..., None]; w = np.full((1, 1, 1), 1.0 / R) if W is None else W[r]
            Pd = _probs(self._A_block(r) - a * pi[sl][:, None, :]); q1 = Pd * (1 - Pd)
            EP[sl] = (w * Pd).sum(1); EaQ[sl] = (w * a * q1).sum(1); E3[sl] = (w * a * a * q1 * (1 - 2 * Pd)).sum(1)
        return EP, EaQ, E3

    # ---------------- equilibrium ----------------
    def solve(self, policy="ban", level="neighborhood", anon=0.2, pbar0=None, damp=0.5, tol=1e-3, max_iter=900, disc_share=0.5, floor_iter=300,
              optout=None):
        N, K = self.A.shape
        c, J, idx = self.S["cost"], self.J, self.idx
        if policy == "floor":
            max_iter = min(max_iter, floor_iter)    # results are stable to within $0.10 by 300 iterations (convergence.py)
        pbar = np.full(J, c + 25.0) if pbar0 is None else pbar0.copy()
        # optout: optional boolean mask of households that decline tracking (overrides the random draw
        # anon_u < anon; used by study.py to make opting out depend on income or shopping habits)
        if policy == "ban":
            ident = np.zeros(N, bool)
        else:
            ident = self.anon_u >= anon if optout is None else ~np.asarray(optout, bool)
        if ident.any():
            if self._hist is None:                     # beliefs are learned under the ban
                self._ban = self.solve("ban")[1] if pbar0 is None else pbar0
                self._hist = True
            B = self.beliefs(level, self._ban)
            ids = np.flatnonzero(ident)
        p = pbar[idx].copy()
        rows = np.repeat(np.arange(N)[:, None], K, 1)
        for it in range(max_iter):
            old_p, old_b = p.copy(), pbar.copy()
            tgt = None
            if policy == "floor":
                dm = damp if it < 60 else (0.2 if it < 120 else 0.08)
            else:
                dm = damp if it < 100 else (0.2 if it < 300 else 0.08)     # smaller steps if cycling
            if ident.any():
                pi = p[ident]
                EP, EaQ, E3 = self._moments(B, ids, pi)
                m = pi - c
                g = EP - m * EaQ; gp = -2 * EaQ + m * E3
                ok = gp < -1e-12
                nt = pi - g / np.where(ok, gp, -1.0)
                fp = c + EP / np.maximum(EaQ, 1e-12)
                tgt = np.where(ok & np.isfinite(nt), nt, 0.5 * pi + 0.5 * fp)
                tgt = np.clip(pi + np.clip(tgt - pi, -15, 15), c, c + 300)
                if policy in ("discount", "floor"):
                    tgt = np.minimum(tgt, pbar[idx[ident]])
                if policy == "floor":
                    # anonymity floor: the posted price may not exceed the median price paid, i.e. at
                    # least half of each store's expected sales must be at the posted price. A store
                    # discounts the households whose best price is furthest below its posted price,
                    # up to half its sales; everyone else pays the posted price.
                    Pt0 = _probs(self.A - self.alpha * p)
                    tot = np.zeros(J); np.add.at(tot, idx, np.where(ident[:, None], 0.0, Pt0))
                    ii = idx[ident]; np.add.at(tot, ii, EP)
                    gap = pbar[ii] - tgt
                    allow = np.zeros_like(tgt, bool)
                    r, k = np.nonzero(gap > 1e-9)
                    if len(r):
                        jj, w = ii[r, k], EP[r, k]
                        o = np.lexsort((-gap[r, k], jj))              # by store, biggest discount first
                        jo, wo = jj[o], w[o]
                        starts = np.r_[0, np.flatnonzero(np.diff(jo)) + 1]
                        cs = np.cumsum(wo)
                        within = cs - np.repeat(cs[starts] - wo[starts], np.diff(np.r_[starts, len(o)]))
                        keep = within <= disc_share * tot[jo]
                        allow[r[o][keep], k[o][keep]] = True
                    tgt = np.where(allow, tgt, pbar[ii])
            # posted prices: anonymous households (true demand) + capped identified (expected)
            Pt = _probs(self.A - self.alpha * p)
            num = np.zeros(J); den = np.zeros(J)
            an = ~ident
            np.add.at(num, idx[an], Pt[an]); np.add.at(den, idx[an], (self.alpha * Pt * (1 - Pt))[an])
            if policy in ("discount", "floor") and ident.any():
                capped = tgt >= pbar[idx[ident]] - 1e-9
                ii = idx[ident]
                np.add.at(num, ii[capped], EP[capped]); np.add.at(den, ii[capped], EaQ[capped])
            newb = np.where(den > 1e-12, c + num / np.maximum(den, 1e-12), pbar)

            pbar = pbar + dm * (np.clip(newb, c, c + 300) - pbar)
            p[~ident] = pbar[idx[~ident]]
            if ident.any():
                p[ident] = pi + dm * (tgt - pi)
                if policy in ("discount", "floor"):
                    p[ident] = np.minimum(p[ident], pbar[idx[ident]])
            step = max(np.abs(p - old_p).max(), np.abs(pbar - old_b).max())
            if policy == "floor":
                # households at the 50% discount cutoff can flip between discounted and not;
                # converge on posted prices and on the average personal price instead
                step = max(np.abs(pbar - old_b).max(), np.abs(p - old_p).mean() / 20)
            if step < tol:
                break
        self.converged, self.iters = step < tol, it + 1
        return p, pbar, ident

    def _median_paid(self, p, P):
        """Purchase-weighted median of the prices each store's customers pay."""
        out = np.full(self.J, np.inf)
        for j in range(self.J):
            m = self.idx == j
            if not m.any():
                continue
            v, w = p[m], P[m]
            o = np.argsort(v); cw = np.cumsum(w[o])
            out[j] = v[o][np.searchsorted(cw, 0.5 * cw[-1])]
        return out

    # ---------------- outcomes ----------------
    def outcomes(self, p, ident):
        c = self.S["cost"]
        V = self.A - self.alpha * p
        P = _probs(V)
        buy = P.sum(1)
        m = np.maximum(V.max(1), 0)
        cs = (m + np.log(np.exp(-m) + np.exp(V - m[:, None]).sum(1))) / self.alpha[:, 0]   # $ per week
        prof = np.zeros(self.J); np.add.at(prof, self.idx, (p - c) * P)
        sales = np.zeros(self.J); np.add.at(sales, self.idx, P)
        paid = (P * p).sum(1) / np.maximum(buy, 1e-12)
        primary = np.take_along_axis(self.d, P.argmax(1)[:, None], 1)[:, 0]
        # price sensitivity at the biggest store: true vs estimated from its own sales data
        j = int(sales.argmax()); hit = self.idx == j
        rows = hit.any(1) & ident
        k = hit[rows].argmax(1)
        pj = p[rows, k]; Pj = P[rows, k]; al = self.alpha[rows, 0]
        true_el = float((-(al * pj) * (1 - Pj) * Pj).sum() / Pj.sum()) if rows.any() else float((-(self.alpha[:, 0] * p[:, 0]) * (1 - P[:, 0])).mean())
        naive = float(np.polyfit(np.log(pj), np.log(Pj), 1)[0]) if rows.sum() > 20 and np.log(pj).std() > 1e-3 else None
        spread = float((np.percentile(pj, 95) - np.percentile(pj, 5)) / np.median(pj)) if rows.sum() > 20 else 0.0
        return dict(P=P, buy=buy, cs=cs, profit=prof.sum() / len(p), paid=paid, primary=primary,
                    true_el=true_el, naive_el=naive, spread=spread, big=j)

    def moments(self, out):
        """Statistics compared with empirical targets (under the ban)."""
        b, inc, car = out["buy"], self.income, self.car
        P = out["P"]
        paid = (P.sum(1) * out["paid"]).sum() / P.sum()
        low = inc < 35
        return dict(price=float(paid), inside=float(b.mean()),
                    bypass=float(out["primary"].mean() / self.d[:, 0].mean()),
                    inc_gap=float(b[inc >= 100].mean() - b[inc < 15].mean()),
                    car_gap=float(b[low & ~car].mean() - b[low & car].mean()))
