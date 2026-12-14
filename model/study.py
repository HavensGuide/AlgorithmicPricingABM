"""Sensitivity map and opt-out stress test for model v2: a conditional policy exercise, not a forecast.

    python study.py all          every step below, in order (resumable: finished runs are cached)
    python study.py reproduce    rerun the best-fitting version and match the saved results
    python study.py grid         store loyalty x income effect, own records vs shared (platform) data
    python study.py optout       who opts out (fixed 10%), and how many opt out
    python study.py tables       CSV of every cached run
    python study.py summary      seed noise vs sensitivity; zero-gain boundaries
    python study.py benchmark    repeat-shopping statistics the model implies (for comparison, not calibration)
    python study.py figures      PNG figures (study_figs.py)

Outputs go to ../study/ (CSV and JSON); finished runs are cached in ../study/_cache/ (git-ignored).

ASSUMPTIONS (all within one model family, model2.py; nothing here is re-estimated)
- Base parameters: the best-fitting of the 32 fitted versions (posterior.json, entry 0), except where varied.
- Grid: xi_sd (spread of households' lasting store loyalty) x gamma (how fast price sensitivity falls with
  income: alpha_i = alpha0 * (income/40k)^-gamma). At each point alpha0 and v0 are refitted so the ban still
  gives a $100 average price and a 68% inside share (robust2.refit_gamma's method); the other three calibration
  moments are recorded, and a point is flagged "within calibration" when its distance to the five targets is no
  worse than the worst of the 32 fitted versions.
  Fitted range = the 10th-90th percentile of the 32 versions (xi_sd 0.27-2.03, gamma 0.009-0.072); everything
  else is a stress scenario. No external estimate of either parameter for grocery shoppers is used.
- Policies compared with the ban (one posted price, no personal prices): personal prices from each store's own
  records ("own") and from shared platform data ("platform"), 10% of households anonymous.
- Opt-out: anonymous households are the top share of a score rho * z + sqrt(1 - rho^2) * e, where z is the
  normal score of a household characteristic's rank and e the normal score of the household's own random draw
  (anon_u in model2.py). rho = 0 is random opt-out. Characteristics: income (lower or higher opt out more),
  purchase probability under the ban (lighter shoppers opt out more) and the share of a household's purchases
  at its top store under the ban (store regulars opt out more). Stores observe their anonymous pool's demand.
- Seeds: 7 (the paper's), 8 and 9. A seed fixes households, their tastes, the stores' prior draws, purchase
  histories and the opt-out draw. Within a seed every policy uses the same households and draws (matched).
- Belief draws: 4,096, as in the paper. Money: $ per household per year (52 weekly $100 baskets) vs the ban.
"""
import glob, json, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import norm, rankdata
from model2 import Site, load_sites
from robust2 import refit_gamma
from calibrate2 import TARGET, TOL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "study")
CACHE = os.path.join(OUT, "_cache")
SITES = load_sites()
POST = json.load(open(os.path.join(HERE, "posterior.json")))["accepted"]
BEST = POST[0]["params"]
WORST_DIST = max(a["dist"] for a in POST)
SEEDS = [7, 8, 9]
XI = [0.1, 0.3, 0.6, 0.9, 1.4, 2.0, 2.8]
GAMMA = [0.0, 0.009, 0.02, 0.034, 0.048, 0.06, 0.072, 0.1, 0.15, 0.2, 0.3, 0.5]
FIT_XI = (0.27, 2.03)          # 10th-90th percentile of xi_sd across the 32 fitted versions
FIT_G = (0.009, 0.072)         # same for gamma
ANON = 0.1
PATTERNS = ["random", "lower_income", "higher_income", "lighter_shoppers", "regulars"]
RATES = [0.05, 0.1, 0.2, 0.4]
W = 52
WORKERS = int(os.environ.get("ABM_WORKERS", "2"))


def cached(name, fn, *a):
    p = os.path.join(CACHE, name + ".json")
    if os.path.exists(p):
        return json.load(open(p))
    r = fn(*a)
    tmp = p + ".tmp"
    json.dump(r, open(tmp, "w")); os.replace(tmp, p)
    return r


def store_sales(s, P):
    q = np.zeros(s.J); np.add.at(q, s.idx, P); return q


def record(s, base, p, pb, idn, pb_ban, w_ban, conv=True):
    """Outcomes of one policy run relative to the ban, matched households."""
    o = s.outcomes(p, idn)
    d = W * (o["cs"] - base["cs"])
    anon = ~idn
    return dict(dcs=float(d.mean()), dprofit=float(W * (o["profit"] - base["profit"])),
                q=[float(d[s.quintile == k].mean()) for k in range(5)],
                anon=float(d[anon].mean()) if anon.any() else None, ident=float(d[idn].mean()) if idn.any() else None,
                anon_q=[float(d[anon & (s.quintile == k)].mean()) if (anon & (s.quintile == k)).any() else None for k in range(5)],
                comp_q=[float((s.quintile[anon] == k).mean()) if anon.any() else None for k in range(5)],
                shelf_pct=float(100 * ((pb * w_ban).sum() / (pb_ban * w_ban).sum() - 1)),
                conv=bool(conv))


def ban(s):
    p, pb, idn = s.solve("ban")
    base = s.outcomes(p, idn)
    return pb, base, store_sales(s, base["P"])


def moments_dist(params):
    ms = []
    for site in SITES.values():
        s = Site(site).set_params(**params)
        p, pb, idn = s.solve("ban"); ms.append(s.moments(s.outcomes(p, idn)))
    m = {k: float(np.mean([x[k] for x in ms])) for k in TARGET}
    return m, float(np.sqrt(np.mean([((m[k] - TARGET[k]) / TOL[k]) ** 2 for k in TARGET])))


# ---------------------------------------------------------------- 1. reproduce
def reproduce():
    out = {"best_fit": {}, "medians": {}}
    res = {}
    for f in glob.glob(os.path.join(HERE, "res2_*_*.json")):
        for i, d in json.load(open(f)).items():
            res.setdefault(int(i), {}).update(d)
    for key, site in SITES.items():
        s = Site(site).set_params(**BEST)
        pb0, base, w = ban(s)
        for pol in ("allow", "discount"):
            for lev in ("neighborhood", "own", "platform", "full"):
                for an in (0.1, 0.4):
                    k = f"{key}|{pol}|{lev}|{an}"
                    p, pb, idn = s.solve(pol, lev, an, pbar0=pb0)
                    r = record(s, base, p, pb, idn, pb0, w, s.converged)
                    saved = res.get(0, {}).get(k)
                    out["best_fit"][k] = dict(now=[r["dcs"], r["dprofit"], r["anon"]],
                                              saved=None if saved is None else [saved["dcs"], saved["dprofit"], saved["anon"]])
    d2 = json.load(open(os.path.join(HERE, "data2.json")))["runs"]
    if len(res) == 32:
        for k, v in d2.items():
            if k.endswith("|0.1") and "|ban|" not in k:
                out["medians"][k] = dict(recomputed=[float(np.median([res[i][k][f] for i in res])) for f in ("dcs", "dprofit", "anon")],
                                         data2=[v["dcs"][1], v["dprofit"][1], v["anon"][1]])
    diffs = [max(abs(a - b) for a, b in zip(v["now"], v["saved"])) for v in out["best_fit"].values() if v["saved"]]
    mdiffs = [max(abs(a - b) for a, b in zip(v["recomputed"], v["data2"])) for v in out["medians"].values()]
    out["max_abs_diff_best_fit"] = max(diffs) if diffs else None
    out["n_best_fit_compared"] = len(diffs)
    out["max_abs_diff_medians"] = max(mdiffs) if mdiffs else None
    out["n_medians_compared"] = len(mdiffs)
    json.dump(out, open(os.path.join(OUT, "reproduce.json"), "w"), indent=1)
    print(f"best-fitting version: {len(diffs)} results rerun, largest difference ${out['max_abs_diff_best_fit']:.4f}/yr")
    if mdiffs:
        print(f"32-version medians: {len(mdiffs)} recomputed from per-version files, largest difference vs data2.json ${max(mdiffs):.3f}")
    else:
        print("32-version medians: per-version files (run2.py output) not present; skipped")


# ---------------------------------------------------------------- 2. loyalty x income-effect grid
def grid_point(xi, g):
    p = refit_gamma(dict(BEST, xi_sd=xi), g)
    m, dist = moments_dist(p)
    runs = []
    for seed in SEEDS:
        for key, site in SITES.items():
            s = Site(site, seed=seed).set_params(**p)
            pb0, base, w = ban(s)
            for lev in ("own", "platform"):
                pp, pb, idn = s.solve("allow", lev, ANON, pbar0=pb0)
                runs.append(dict(seed=seed, site=key, level=lev, ess=getattr(s, "ess", None),
                                 **record(s, base, pp, pb, idn, pb0, w, s.converged)))
    return dict(xi_sd=xi, gamma=g, params=p, moments=m, dist=dist, runs=runs)


def _grid_job(a):
    xi, g = a
    t = time.time()
    r = cached(f"grid_{xi}_{g}", grid_point, xi, g)
    print(f"  grid xi_sd={xi} gamma={g} done ({time.time() - t:.0f} s)", flush=True)
    return r


def grid():
    jobs = [(xi, g) for g in GAMMA for xi in XI]
    with Pool(WORKERS) as pool:
        res = pool.map(_grid_job, jobs, chunksize=1)
    print(f"grid: {len(res)} points x {len(SEEDS)} seeds x {len(SITES)} neighborhoods")


# ---------------------------------------------------------------- 3. opt-out stress test
def optout_mask(s, base, pattern, rho, rate):
    N = len(s.income)
    e = norm.ppf(np.clip(1 - s.anon_u, 1e-9, 1 - 1e-9))           # the household's own random draw
    if pattern == "random":
        score = e
    else:
        z = {"lower_income": -s.income, "higher_income": s.income, "lighter_shoppers": -base["buy"],
             "regulars": base["P"].max(1) / np.maximum(base["buy"], 1e-12)}[pattern]
        u = norm.ppf((rankdata(z) - 0.5) / N)
        score = rho * u + np.sqrt(1 - rho ** 2) * e
    m = np.zeros(N, bool); m[np.argsort(-score, kind="stable")[: int(round(rate * N))]] = True
    return m


def optout_runs(i, key, seed, configs):
    s = Site(SITES[key], seed=seed).set_params(**POST[i]["params"])
    pb0, base, w = ban(s)
    out = []
    for pattern, rho, pol, rate in configs:
        m = optout_mask(s, base, pattern, rho, rate)
        p, pb, idn = s.solve(pol, "own", rate, pbar0=pb0, optout=m)
        out.append(dict(version=i, site=key, seed=seed, pattern=pattern, rho=rho, policy=pol, rate=rate,
                        **record(s, base, p, pb, idn, pb0, w, s.converged)))
    return out


def _opt_job(a):
    name, i, key, seed, configs = a
    t = time.time()
    r = cached(name, optout_runs, i, key, seed, configs)
    print(f"  {name} done ({time.time() - t:.0f} s)", flush=True)
    return r


def optout_jobs():
    J = []
    base_cfg = [(pt, 0.0 if pt == "random" else 0.5, pol, ANON) for pt in PATTERNS for pol in ("allow", "discount")]
    for key in SITES:
        J.append((f"opt_bestfit_floor_{key}", 0, key, 7,
                  [("random", 0.0, "floor", ANON)] + [(pt, r, "floor", ANON) for pt in PATTERNS[1:] for r in (0.5, 0.9)]))
        J.append((f"opt_bestfit_strong_{key}", 0, key, 7, [(pt, 0.9, pol, ANON) for pt in PATTERNS[1:] for pol in ("allow", "discount")]))
        J.append((f"opt_rates_{key}", 0, key, 7, [(pt, 0.0 if pt == "random" else 0.5, "discount", r)
                                                   for pt in ("random", "lower_income", "higher_income") for r in RATES]))
        for seed in SEEDS[1:]:
            J.append((f"opt_seed{seed}_{key}", 0, key, seed, base_cfg))
        for i in range(len(POST)):
            J.append((f"opt_v{i}_{key}", i, key, 7, base_cfg))
    return J


def optout():
    J = optout_jobs()
    with Pool(WORKERS) as pool:
        res = pool.map(_opt_job, J, chunksize=1)
    print(f"opt-out: {len(J)} jobs, {sum(len(r) for r in res)} policy runs")


# ---------------------------------------------------------------- 4. tables
def tables():
    import csv
    rows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "grid_*.json"))):
        r = json.load(open(f))
        lab = "fitted range" if (FIT_XI[0] <= r["xi_sd"] <= FIT_XI[1] and FIT_G[0] <= r["gamma"] <= FIT_G[1]) else "stress scenario"
        for x in r["runs"]:
            rows.append(dict(xi_sd=r["xi_sd"], gamma=r["gamma"], label=lab, calib_dist=round(r["dist"], 3),
                             within_calibration=r["dist"] <= WORST_DIST, seed=x["seed"], site=x["site"], level=x["level"],
                             shoppers=x["dcs"], stores=x["dprofit"], poorest_fifth=x["q"][0], richest_fifth=x["q"][4],
                             q2=x["q"][1], q3=x["q"][2], q4=x["q"][3], anonymous=x["anon"], converged=x["conv"],
                             ess=x["ess"], alpha0=r["params"]["alpha0"], v0=r["params"]["v0"],
                             **{f"m_{k}": v for k, v in r["moments"].items()}))
    with open(os.path.join(OUT, "grid_runs.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    orows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "opt_*.json"))):
        for x in json.load(open(f)):
            q, aq, cq = x.pop("q"), x.pop("anon_q"), x.pop("comp_q")
            x.update({f"q{k + 1}": q[k] for k in range(5)}, **{f"optout_q{k + 1}": aq[k] for k in range(5)},
                     **{f"optout_share_q{k + 1}": cq[k] for k in range(5)}, job=os.path.basename(f)[:-5])
            orows.append(x)
    if orows:
        with open(os.path.join(OUT, "optout_runs.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(orows[0])); wr.writeheader(); wr.writerows(orows)
    print(f"tables: {len(rows)} grid runs, {len(orows)} opt-out runs")


# ---------------------------------------------------------------- 5. noise vs sensitivity
DRAW_ERR = 5.0   # $/yr: largest change in a shared-data result between 4,096 and 8,192 belief draws (convergence.json)


def _verdict(vals, draw_sensitive):
    """Mean, SE across seeds, and whether the sign is resolved."""
    v = np.array(vals, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    why = []
    if abs(m) < 2 * se:
        why.append("within 2 SE of zero")
    if np.sign(v).min() != np.sign(v).max():
        why.append("seeds disagree in sign")
    if draw_sensitive and abs(m) < DRAW_ERR:
        why.append(f"within ${DRAW_ERR:.0f} draw error")
    return m, se, "; ".join(why)


def grid_summary():
    """One row per neighborhood x comparison x grid point: mean of the 3 seeds, its SE, and an 'unresolved' reason."""
    rows = []
    for f in sorted(glob.glob(os.path.join(CACHE, "grid_*.json"))):
        r = json.load(open(f))
        lab = "fitted range" if (FIT_XI[0] <= r["xi_sd"] <= FIT_XI[1] and FIT_G[0] <= r["gamma"] <= FIT_G[1]) else "stress scenario"
        for key in SITES:
            by = {(x["seed"], x["level"]): x for x in r["runs"] if x["site"] == key}
            for comp in ("own", "platform", "platform_minus_own"):
                def get(field, k=None):
                    out = []
                    for sd in SEEDS:
                        a, b = by[(sd, "own")], by[(sd, "platform")]
                        val = (lambda x: x[field] if k is None else x[field][k])
                        out.append(val(a) if comp == "own" else val(b) if comp == "platform" else val(b) - val(a))
                    return out
                m, se, why = _verdict(get("dcs"), comp != "own")
                conv = all(by[(sd, lv)]["conv"] for sd in SEEDS for lv in ("own", "platform"))
                rows.append(dict(site=key, comparison=comp, xi_sd=r["xi_sd"], gamma=r["gamma"], label=lab,
                                 within_calibration=bool(r["dist"] <= WORST_DIST), calib_dist=round(r["dist"], 3),
                                 shoppers=round(m, 2), shoppers_se=round(se, 2),
                                 seed7=round(get("dcs")[0], 2), seed8=round(get("dcs")[1], 2), seed9=round(get("dcs")[2], 2),
                                 unresolved=why, poorest_fifth=round(float(np.mean(get("q", 0))), 2),
                                 richest_fifth=round(float(np.mean(get("q", 4))), 2),
                                 stores=round(float(np.mean(get("dprofit"))), 2),
                                 stores_se=round(float(np.std(get("dprofit"), ddof=1) / np.sqrt(len(SEEDS))), 2),
                                 converged=conv))
    return rows


def boundaries(rows):
    """Where the mean shopper gain changes sign between neighboring gamma values (at fixed xi_sd), by linear
    interpolation; 'unresolved' if either neighbor's sign is unresolved."""
    out = []
    for key in SITES:
        for comp in ("own", "platform", "platform_minus_own"):
            for xi in XI:
                col = sorted([r for r in rows if r["site"] == key and r["comparison"] == comp and r["xi_sd"] == xi],
                             key=lambda r: r["gamma"])
                for a, b in zip(col, col[1:]):
                    if np.sign(a["shoppers"]) != np.sign(b["shoppers"]):
                        g0 = a["gamma"] + (b["gamma"] - a["gamma"]) * a["shoppers"] / (a["shoppers"] - b["shoppers"])
                        out.append(dict(site=key, comparison=comp, xi_sd=xi, gamma_zero=round(g0, 4),
                                        between=f"{a['gamma']}-{b['gamma']}", direction="gain to loss" if a["shoppers"] > 0 else "loss to gain",
                                        resolved=not (a["unresolved"] or b["unresolved"]),
                                        in_fitted_range=FIT_XI[0] <= xi <= FIT_XI[1] and g0 <= FIT_G[1] and g0 >= FIT_G[0]))
    return out


def summary():
    import csv
    rows = grid_summary()
    for name, data in (("grid_summary.csv", rows), ("grid_boundaries.csv", boundaries(rows))):
        if data:
            with open(os.path.join(OUT, name), "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
    n_un = sum(bool(r["unresolved"]) for r in rows)
    print(f"summary: {len(rows)} cells, {n_un} with an unresolved sign")
    if os.path.exists(os.path.join(OUT, "optout_runs.csv")):
        optout_summary()


def optout_summary():
    """32 fitted versions, 10% opt out, own records: medians and 10th-90th percentiles by who opts out, plus the
    matched (same version, same households) difference from random opt-out for the households that opt out."""
    import pandas as pd
    o = pd.read_csv(os.path.join(OUT, "optout_runs.csv"))
    v = o[o.job.str.startswith("opt_v")]
    rows = []
    for (site, pol, pat), x in v.groupby(["site", "policy", "pattern"]):
        r = dict(site=site, policy=pol, pattern=pat, rho=float(x.rho.iloc[0]), versions=len(x), converged=int(x.conv.sum()))
        for f, name in (("dcs", "all_households"), ("anon", "opt_outs"), ("ident", "tracked"), ("shelf_pct", "posted_price_pct"),
                        ("dprofit", "stores"), ("q1", "poorest_fifth"), ("q5", "richest_fifth")):
            r.update({f"{name}_median": round(x[f].median(), 2), f"{name}_p10": round(x[f].quantile(.1), 2),
                      f"{name}_p90": round(x[f].quantile(.9), 2)})
        r["opt_outs_lose"] = int((x.anon < 0).sum()); r["all_households_lose"] = int((x.dcs < 0).sum())
        rnd = v[(v.site == site) & (v.policy == pol) & (v.pattern == "random")].set_index("version")
        d = (x.set_index("version").anon - rnd.anon).dropna()
        dp = (x.set_index("version").q1 - rnd.q1).dropna()
        r.update(opt_outs_vs_random_median=round(d.median(), 2), opt_outs_vs_random_min=round(d.min(), 2),
                 opt_outs_vs_random_max=round(d.max(), 2), opt_outs_vs_random_same_sign=int((np.sign(d) == np.sign(d.median())).sum()),
                 poorest_fifth_vs_random_median=round(dp.median(), 2))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "optout_summary.csv"), index=False)
    print(f"opt-out summary: {len(rows)} rows; {int((~o.conv).sum())} of {len(o)} opt-out runs not converged")


# ---------------------------------------------------------------- 6. what the model implies about repeat shopping
def bench_point(xi, g):
    r = json.load(open(os.path.join(CACHE, f"grid_{xi}_{g}.json")))
    out = {}
    for key, site in SITES.items():
        s = Site(site, seed=7).set_params(**r["params"])
        pb0, base, w = ban(s)
        P = base["P"]
        n = s.history(pb0)[:, :-1]                       # 26 weekly trips: visits to each considered store
        tot = n.sum(1); ok = tot >= 4
        top = n[ok].max(1) / tot[ok]
        out[key] = dict(repeat=float((P ** 2).sum() / (P.sum(1) ** 2).sum()),     # P(next trip same store | both at a considered store)
                        top_share=float(top.mean()), majority=float((top > 0.5).mean()))
    return dict(xi_sd=xi, gamma=g, **out)


def _bench_job(a):
    return cached(f"bench_{a[0]}_{a[1]}", bench_point, *a)


def benchmark():
    import csv
    jobs = [(xi, g) for g in GAMMA for xi in XI]
    with Pool(WORKERS) as pool:
        res = pool.map(_bench_job, jobs, chunksize=1)
    rows = [dict(xi_sd=r["xi_sd"], gamma=r["gamma"], site=k, repeat_trip=round(r[k]["repeat"], 3),
                 top_store_share=round(r[k]["top_share"], 3), majority_at_one_store=round(r[k]["majority"], 3))
            for r in res for k in SITES]
    with open(os.path.join(OUT, "repeat_shopping.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"benchmark: {len(rows)} rows")


# ---------------------------------------------------------------- 7. figures
def figures():
    import study_figs
    study_figs.style()
    study_figs.make_all(OUT)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("reproduce", reproduce), ("grid", grid), ("optout", optout), ("tables", tables),
                     ("summary", summary), ("benchmark", benchmark), ("figures", figures)]:
        if step in (name, "all"):
            t = time.time(); print(f"== {name}", flush=True); fn(); print(f"== {name} done in {(time.time() - t) / 60:.1f} min", flush=True)
