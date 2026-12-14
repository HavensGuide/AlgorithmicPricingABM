"""Figures for study.py (reads the CSVs it writes to ../study/). Plain matplotlib; run via `python study.py figures`."""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

NAMES = {"east_harlem": "East Harlem", "hunts_point": "Hunts Point"}
PATTERN_LABEL = {"random": "Random", "lower_income": "Lower\nincome", "higher_income": "Higher\nincome",
                 "lighter_shoppers": "Lighter\nshoppers", "regulars": "Store\nregulars"}
INK, GREY = "#222222", "#6B6B6B"


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _f(x):
    return None if x in ("", "None", None) else float(x)


# ------------------------------------------------------------------ loyalty x income-effect maps
def fig_grid(out, site, fit_xi=(0.27, 2.03), fit_g=(0.009, 0.072)):
    rows = [r for r in _read(os.path.join(out, "grid_summary.csv")) if r["site"] == site]
    xis = sorted({float(r["xi_sd"]) for r in rows}); gs = sorted({float(r["gamma"]) for r in rows})
    comps = [("own", "Own-store records\nvs one posted price"), ("platform", "Shared data\nvs one posted price"),
             ("platform_minus_own", "Shared data\nvs own-store records")]
    M = {c: np.full((len(gs), len(xis)), np.nan) for c, _ in comps}
    U = {c: np.zeros((len(gs), len(xis)), bool) for c, _ in comps}
    for r in rows:
        i, j = gs.index(float(r["gamma"])), xis.index(float(r["xi_sd"]))
        M[r["comparison"]][i, j] = float(r["shoppers"]); U[r["comparison"]][i, j] = bool(r["unresolved"])
    lim = max(np.nanmax(np.abs(m)) for m in M.values())
    norm = TwoSlopeNorm(0, -lim, lim)
    plt.rcParams["hatch.linewidth"] = 0.4
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.4), sharex=True, gridspec_kw=dict(hspace=0.22))
    for ax, (c, title) in zip(axes, comps):
        m = M[c]
        im = ax.imshow(m, cmap="RdBu", norm=norm, origin="lower", aspect="auto")
        for i in range(len(gs)):
            for j in range(len(xis)):
                v = m[i, j]
                if np.isnan(v):
                    continue
                dark = abs(norm(v) - 0.5) > 0.32
                if U[c][i, j]:
                    ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", lw=0,
                                           ec="#FFFFFF" if dark else "#B5B5B5"))
                txt = f"{v:.0f}" if abs(v) >= 0.5 else ("+0" if v > 0 else "−0")
                ax.text(j, i, txt.replace("-", "−"), ha="center", va="center", fontsize=7,
                        color="white" if dark else INK, fontweight="normal" if U[c][i, j] else "bold")
                # zero-gain boundary: edges between cells of opposite sign
                if j + 1 < len(xis) and not np.isnan(m[i, j + 1]) and np.sign(v) != np.sign(m[i, j + 1]):
                    ax.plot([j + .5, j + .5], [i - .5, i + .5], color=INK, lw=1.8, solid_capstyle="projecting")
                if i + 1 < len(gs) and not np.isnan(m[i + 1, j]) and np.sign(v) != np.sign(m[i + 1, j]):
                    ax.plot([j - .5, j + .5], [i + .5, i + .5], color=INK, lw=1.8, solid_capstyle="projecting")
        j0 = min(j for j, x in enumerate(xis) if x >= fit_xi[0]); j1 = max(j for j, x in enumerate(xis) if x <= fit_xi[1])
        i0 = min(i for i, g in enumerate(gs) if g >= fit_g[0]); i1 = max(i for i, g in enumerate(gs) if g <= fit_g[1])
        ax.add_patch(Rectangle((j0 - .5, i0 - .5), j1 - j0 + 1, i1 - i0 + 1, fill=False, ls=(0, (3, 2)), lw=1.1, ec=INK))
        ax.set_xticks(range(len(xis)), [f"{x:g}" for x in xis]); ax.set_yticks(range(len(gs)), [f"{g:g}" for g in gs])
        ax.set_title(title.replace("\n", " "))
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_ylabel("Income effect (γ)")
    axes[-1].set_xlabel("Store loyalty spread (ξ sd)")
    cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02, aspect=30)
    cb.set_label("Average shopper gain ($ per household per year)")
    cb.ax.tick_params(labelsize=7)
    fig.text(0.125, 0.915, f"{NAMES[site]}: average shopper gain across loyalty and income-effect scenarios",
             ha="left", va="bottom", fontsize=9, fontweight="bold")
    path = os.path.join(out, f"fig_grid_{site}.png")
    fig.savefig(path)
    return fig, path


# ------------------------------------------------------------------ who opts out, at a fixed 10%
def _optout_rows(out):
    return _read(os.path.join(out, "optout_runs.csv"))


def fig_optout(out, policy="discount"):
    rows = [r for r in _optout_rows(out) if r["job"].startswith("opt_v") and r["policy"] == policy
            and abs(float(r["rate"]) - 0.1) < 1e-9]
    pats = list(PATTERN_LABEL)
    cols = [("shelf_pct", "Posted price\nchange (%)", "Posted (shelf) price"),
            ("anon", "Households that opt out\n($ per household per year)", "Households that opt out"),
            ("ident", "Tracked households\n($ per household per year)", "Tracked households")]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.6), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.12, wspace=0.08))
    rng = np.random.default_rng(0)
    for c_i, site in enumerate(NAMES):
        for r_i, (field, ylab, title) in enumerate(cols):
            ax = axes[r_i, c_i]
            for k, p in enumerate(pats):
                v = np.array([float(r[field]) for r in rows if r["site"] == site and r["pattern"] == p])
                ax.scatter(k + rng.uniform(-.12, .12, len(v)), v, s=7, color="#4C72B0" if p == "random" else GREY,
                           alpha=0.55, lw=0, zorder=2)
                ax.plot([k - .25, k + .25], [np.median(v)] * 2, color=INK, lw=1.8, zorder=3)
            ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
            ax.margins(y=0.08)
            if c_i == 0:
                ax.set_ylabel(ylab)
            if r_i == 0:
                ax.set_title(NAMES[site])
            ax.set_xticks(range(len(pats)), [PATTERN_LABEL[p] for p in pats])
    axes[-1, 0].set_xlabel("Who opts out (10% of households)", x=1.04)
    rule = "personal prices only as discounts below the posted price" if policy == "discount" else "personal prices allowed above or below the posted price"
    fig.text(0.125, 0.925, f"Who opts out changes who pays: {rule}", ha="left", va="bottom", fontsize=9, fontweight="bold")
    path = os.path.join(out, f"fig_optout_{policy}.png")
    fig.savefig(path)
    return fig, path


def fig_rates(out):
    rows = [r for r in _optout_rows(out) if r["job"].startswith("opt_rates")]
    lines = [("random", "Random", "#4C72B0", "o", "-"), ("lower_income", "Lower income", "#C44E52", "s", "--"),
             ("higher_income", "Higher income", "#55A868", "^", ":")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.15, wspace=0.08))
    for c_i, site in enumerate(NAMES):
        for r_i, (field, ylab) in enumerate([("shelf_pct", "Posted price change (%)"),
                                             ("anon", "Households that opt out\n($ per household per year)")]):
            ax = axes[r_i, c_i]
            for p, lab, col, mk, ls in lines:
                pts = sorted((100 * float(r["rate"]), float(r[field])) for r in rows if r["site"] == site and r["pattern"] == p)
                x, y = zip(*pts)
                ax.plot(x, y, color=col, marker=mk, ls=ls, lw=1.3, ms=4, label=lab)
            ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
            ax.set_xticks([5, 10, 20, 40]); ax.margins(0.06)
            if c_i == 0:
                ax.set_ylabel(ylab)
            if r_i == 0:
                ax.set_title(NAMES[site])
            else:
                ax.set_xlabel("Share of households that opt out (%)")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=3, title="Who opts out more often:",
                      title_fontsize=8, alignment="left")
    path = os.path.join(out, "fig_optout_rates.png")
    fig.savefig(path)
    return fig, path


def make_all(out):
    figs = [fig_grid(out, s) for s in NAMES]
    if os.path.exists(os.path.join(out, "optout_runs.csv")):
        figs += [fig_optout(out, "discount"), fig_optout(out, "allow"), fig_rates(out)]
    for f, p in figs:
        plt.close(f)
        print("  wrote", os.path.relpath(p, out))
    return figs
