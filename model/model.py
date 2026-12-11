"""Agent-based model of personalized (surveillance) pricing.

Shoppers buy one weekly grocery basket from one of J stores, or go elsewhere
(the outside option). Shopper i's value of buying at store j is

    V_ij = v_i + b_ij - p_ij,

where v_i is how much the shopper values the basket (higher for higher-income
shoppers), b_ij is the shopper's loyalty to store j, and p_ij is the price the
store offers. Choice is logit with scale mu (taste noise no one can observe).

Stores that buy shopper data see a noisy signal of (v_i, b_i). Data quality
q in [0, 1] is the share of the variation in those traits the data predicts
(an R-squared): q = 0 means no information, q = 1 means stores know exactly.
All stores with data buy the same signal (one data broker).

A store with data sets a personal price for every shopper that maximizes its
expected profit given its posterior and rivals' prices. A store without data,
or any store under a ban, sets one price for everyone. Prices are solved as a
Nash equilibrium by damped best-response iteration.
"""
import numpy as np

DEFAULTS = dict(
    n_consumers=4000,   # simulated shoppers
    n_draws=128,        # posterior draws per shopper (shared Sobol set)
    cost=75.0,          # store's cost of a basket that sells for about $100
    mu=8.0,             # logit taste noise, $
    v_mean=110.0,       # mean basket value, $ (set by calibrate.py)
    v_sd=20.0,          # spread of basket value across shoppers, $
    b_sd=12.0,          # spread of store loyalty, $
    income_corr=0.6,    # correlation of basket value with income
    seed=11,
)


def _probs(V, mu):
    """Logit choice probabilities with an outside option of value 0. V[..., J]."""
    m = np.maximum(V.max(-1, keepdims=True), 0.0)
    e = np.exp((V - m) / mu)
    return e / (np.exp(-m / mu) + e.sum(-1, keepdims=True))


class Market:
    def __init__(self, n_firms, **kw):
        P = {**DEFAULTS, **kw}
        self.P, self.J = P, n_firms
        rng = np.random.default_rng(P["seed"])
        N = self.N = P["n_consumers"]
        z = rng.standard_normal(N)                      # income index
        self.quintile = np.searchsorted(np.quantile(z, [.2, .4, .6, .8]), z)
        r = P["income_corr"]
        self.zv = r * z + np.sqrt(1 - r * r) * rng.standard_normal(N)   # standardized value
        self.zb = rng.standard_normal((N, n_firms))                     # standardized loyalty
        # match the population's moments to the prior stores hold about it
        self.zv = (self.zv - self.zv.mean()) / self.zv.std()
        self.zb = (self.zb - self.zb.mean(0)) / self.zb.std(0)
        # signal noise (common to every store with data) and posterior draws
        self.ev = rng.standard_normal(N)
        self.eb = rng.standard_normal((N, n_firms))
        # posterior draws: one shared, scrambled Sobol set of standardized normal
        # draws (moment-matched) for every shopper, so a store that knows nothing
        # about shoppers prices them all alike, and integration error stays small
        from scipy.stats import norm, qmc
        R = P["n_draws"]
        d = norm.ppf(qmc.Sobol(1 + n_firms, scramble=True, seed=P["seed"]).random(R))
        d = (d - d.mean(0)) / d.std(0)
        self.dv = np.broadcast_to(d[:, 0], (N, R))
        self.db = np.broadcast_to(d[:, 1:], (N, R, n_firms))
        self.optout_u = rng.random(N)

    @property
    def v(self):
        return self.P["v_mean"] + self.P["v_sd"] * self.zv

    @property
    def b(self):
        return self.P["b_sd"] * self.zb

    def belief_draws(self, r, reveals="both"):
        """Posterior draws of v_i + b_ij for a store whose data has quality r_i (per shopper).

        reveals: 'both' (data shows basket value and store loyalty) or 'value'
        (data shows basket value only; loyalty stays unknown).
        """
        P = self.P
        rl = r if reveals == "both" else np.zeros_like(r)
        r = r[:, None]
        mv = P["v_mean"] + P["v_sd"] * (r * self.zv[:, None] + np.sqrt(r * (1 - r)) * self.ev[:, None])
        vd = mv + P["v_sd"] * np.sqrt(1 - r) * self.dv                  # (N, R)
        r3 = rl[:, None, None]
        mb = P["b_sd"] * (r3 * self.zb[:, None, :] + np.sqrt(r3 * (1 - r3)) * self.eb[:, None, :])
        bd = mb + P["b_sd"] * np.sqrt(1 - r3) * self.db                 # (N, R, J)
        return vd[:, :, None] + bd

    def solve(self, policy="ban", quality=0.0, access="equal", optout=0.0, reveals="both",
              damp=0.5, tol=1e-5, max_iter=3000):
        """Equilibrium prices.

        policy: 'ban' (one price per store), 'allow' (stores with data personalize),
                'disclose' (allowed, but a share `optout` of shoppers act on the
                price label by blocking tracking, so stores have no data on them).
        access: 'equal' (every store buys the data) or 'leader' (only store 0 does).
        reveals: what the data shows, 'both' (value and loyalty) or 'value' only.
        """
        P, N, J = self.P, self.N, self.J
        c, mu = P["cost"], P["mu"]
        if policy == "ban" or quality <= 0:
            # one price per store, set against the shopper distribution stores know
            # (the prior); same as personalizing with no data, so solve one shopper
            Vbel = self.belief_draws(np.zeros(N), reveals)[:1]
            p1, ok, it = self._newton(Vbel, np.full((1, J), c + 25.0), np.ones(J, bool), None, damp, tol, max_iter)
            self.converged, self.iters = ok, it
            return np.repeat(p1, N, 0)
        pers = np.ones(J, bool) if access == "equal" else np.arange(J) == 0
        r = np.full(N, min(quality, 1.0))
        if policy == "disclose":
            r[self.optout_u < optout] = 0.0
        Vbel = self.belief_draws(r, reveals)
        Vtrue = self.v[:, None] + self.b
        p, ok, it = self._newton(Vbel, np.full((N, J), c + 25.0), pers, Vtrue, damp, tol, max_iter)
        self.converged, self.iters = ok, it
        return p

    def _newton(self, Vbel, p, pers, Vtrue, damp, tol, max_iter):
        """Best-response iteration. Stores in `pers` take Newton steps on each
        shopper's first-order condition, one store at a time; the others set one
        price against the true population (Vtrue), by damped fixed point."""
        c, mu = self.P["cost"], self.P["mu"]
        step = np.inf
        for it in range(max_iter):
            old = p.copy()
            for j in np.flatnonzero(pers):
                Pd = _probs(Vbel - p[:, None, :], mu)[:, :, j]
                q1 = Pd * (1 - Pd)
                EP, EPP = Pd.mean(1), q1.mean(1)
                E3 = (q1 * (1 - 2 * Pd)).mean(1)
                m = p[:, j] - c
                g = EP - m / mu * EPP
                gp = -2 * EPP / mu + m / mu ** 2 * E3
                fp = c + mu * EP / np.maximum(EPP, 1e-12)          # fixed-point fallback
                ok = gp < -1e-12
                nt = p[:, j] - g / np.where(ok, gp, -1.0)
                tgt = np.where(ok & np.isfinite(nt), nt, 0.5 * p[:, j] + 0.5 * fp)
                p[:, j] = np.minimum(p[:, j] + np.clip(tgt - p[:, j], -20, 20), c + 400.0)
            if (~pers).any():
                Pt = _probs(Vtrue - p, mu)
                pu = c + mu * Pt.sum(0) / np.maximum((Pt * (1 - Pt)).sum(0), 1e-12)
                p[:, ~pers] = (damp * p + (1 - damp) * pu[None, :])[:, ~pers]
            step = np.abs(p - old).max()
            if step < tol:
                break
        return p, step < tol, it + 1

    def outcomes(self, p):
        """Shopper- and store-level results for a price matrix p (N x J)."""
        mu, c = self.P["mu"], self.P["cost"]
        V = self.v[:, None] + self.b - p
        Pt = _probs(V, mu)
        buy = Pt.sum(1)
        m = np.maximum(V.max(1), 0)
        cs = m + mu * np.log(np.exp(-m / mu) + np.exp((V - m[:, None]) / mu).sum(1))   # inclusive value
        paid = (Pt * p).sum(1) / np.maximum(buy, 1e-12)
        profit = ((p - c) * Pt).mean(0)
        share = Pt.sum(0) / Pt.sum()
        # own-price elasticity each shopper has at store 0, and the one an analyst would
        # estimate by regressing purchases on prices across shoppers (store 0's data)
        true_el = -(p[:, 0] / mu) * (1 - Pt[:, 0])
        true_el_w = float((true_el * Pt[:, 0]).sum() / Pt[:, 0].sum())
        lp, lq = np.log(p[:, 0]), np.log(np.maximum(Pt[:, 0], 1e-12))
        naive = float(np.polyfit(lp, lq, 1)[0]) if lp.std() > 1e-4 else None
        return dict(Pt=Pt, buy=buy, cs=cs, paid=paid, profit=profit, share=share,
                    true_el=true_el_w, naive_el=naive)
