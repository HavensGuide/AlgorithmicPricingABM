"""Figures for the essay (site/index.html). Reads model/data2.json, model/versions.json,
model/sweep_floor.json, model/bots.json and data/shapes.json.
Writes site/img/*.svg (desktop) and site/img/*_m.svg (phones) with live text (font set by the page)."""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

OUT = Path("site/img"); OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, LINE, BG = "#15171a", "#4d535c", "#dfe2e6", "#ffffff"
GAIN, LOSS, GREY, LAND, WATER, TAG = "#1f5fbf", "#d7263d", "#9aa1a9", "#eef0f2", "#d6e4ef", "#ffd83d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "none", "text.usetex": False,
                     "text.parse_math": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
D = json.load(open("model/data2.json"))["runs"]
V = json.load(open("model/versions.json"))
SW = json.load(open("model/sweep_floor.json"))
B = json.load(open("model/bots.json"))
SH = json.load(open("data/shapes.json"))
SITES = [("east_harlem", "East Harlem"), ("hunts_point", "Hunts Point")]
money = lambda v: "$0" if abs(v) < 0.5 else ("+" if v > 0 else "−") + f"${abs(v):.0f}"


def save(fig, name):
    p = OUT / f"{name}.svg"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08)
    s = p.read_text()
    s = re.sub(r"font-family:'?DejaVu Sans'?", "font-family:'Inter Tight',Inter,'Helvetica Neue',Arial,sans-serif", s)
    s = s.replace('font-family="DejaVu Sans"', "font-family=\"'Inter Tight',Inter,Arial,sans-serif\"")
    p.write_text(s)
    plt.close(fig)


# 1. hero map: East Harlem, best-fitting version, stores' own purchase histories, 10% anonymous
def hero(m=False):
    key = "east_harlem"
    val = D[f"{key}|allow|own|0.1"]["detail"]["tract"]
    stores = D[f"{key}|ban|None|0.1"]["shoppers"]["stores"]
    fig, ax = plt.subplots(figsize=(5.2, 6.0) if m else (10, 6.6))
    ax.set_facecolor(WATER)
    cm = LinearSegmentedColormap.from_list("gl", [LOSS, "#f4b3bb", "#f7f7f5", "#aac4ea", GAIN])
    norm = TwoSlopeNorm(vmin=-75, vcenter=0, vmax=75)
    ctx, polys, vals = [], [], []
    for t in SH[key]["tracts"]:
        rings = [np.array(r) for r in t["rings"]]
        if t["i"] < 0 or val[t["i"]] is None:
            ctx += rings
        else:
            polys += rings; vals += [val[t["i"]]] * len(rings)
    ax.add_collection(PolyCollection(ctx, facecolor=LAND, edgecolor="white", linewidth=0.5))
    ax.add_collection(PolyCollection(polys, array=np.array(vals), cmap=cm, norm=norm, edgecolor="white", linewidth=0.7))
    sx = np.array([s["x"] for s in stores]); sy = np.array([s["y"] for s in stores]); sq = np.array([s["sqft"] for s in stores])
    ax.scatter(sx, sy, marker="s", s=(2.2 + np.sqrt(sq) / 40) ** 2, color=INK, edgecolors="white", linewidths=0.8, zorder=4)
    # label the biggest gain and the biggest loss
    cen = {}
    for t in SH[key]["tracts"]:
        if t["i"] >= 0:
            r = np.array(max(t["rings"], key=len)); cen[t["i"]] = r.mean(0)
    hi = max(cen, key=lambda i: val[i]); lo = min(cen, key=lambda i: val[i])
    ax.annotate(f"gains about ${val[hi]:.0f} a year", cen[hi], (cen[hi][0] + (0.25 if m else 0.9), cen[hi][1] - (1.15 if m else 0.85)),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    ax.annotate(f"loses about ${-val[lo]:.0f} a year", cen[lo], (cen[lo][0] - (0.4 if m else 1.6), cen[lo][1] + (1.0 if m else 0.75)),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    x0, y0, x1, y1 = SH[key]["box"]
    if m:
        x0, x1 = -1.75, 1.75
    yb = y0 + 0.25
    ax.plot([x1 - 1.35, x1 - 0.35], [yb, yb], color=INK, lw=2); ax.text(x1 - 0.85, yb + 0.1, "1 km", ha="center", fontsize=10)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    # small legend bar
    cax = ax.inset_axes([0.05, 0.035, 0.42, 0.022] if m else [0.04, 0.035, 0.30, 0.02])
    g = np.linspace(-75, 75, 151)[None, :]
    cax.imshow(g, aspect="auto", cmap=cm, norm=norm, extent=(-75, 75, 0, 1))
    cax.set_yticks([]); cax.set_xticks([-75, 0, 75], ["loses $75", "$0", "gains $75"], fontsize=9.5)
    cax.set_title("average household, $ a year", fontsize=9.5, color=MUTED, loc="left", pad=3)
    cax.tick_params(length=0, pad=3)
    for s in cax.spines.values(): s.set_visible(False)
    save(fig, "hero_map" + ("_m" if m else ""))


# 2. what each kind of data does: medians across the 32 fitted versions
def ladder(m=False):
    LEV = [("neighborhood", "Address only"), ("own", "Each store's own\npurchase history"), ("platform", "Platform data\n(every store)"), ("full", "Everything,\nincluding income")]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 7.4), gridspec_kw=dict(hspace=0.45)) if m else plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw=dict(wspace=0.08))
    for k, (ax, (key, name)) in enumerate(zip(axes, SITES)):
        y = np.arange(len(LEV))[::-1]
        sh = [D[f"{key}|allow|{l}|0.1"]["dcs"][1] for l, _ in LEV]
        st = [D[f"{key}|allow|{l}|0.1"]["dprofit"][1] for l, _ in LEV]
        h = 0.36
        ax.barh(y + h / 2, sh, h, color=GAIN, label="Shoppers")
        ax.barh(y - h / 2, st, h, color=GREY, label="Stores")
        for yi, a, b in zip(y, sh, st):
            ax.text(a + (0.3 if a >= 0 else -0.3), yi + h / 2, money(a), va="center", ha="left" if a >= 0 else "right", fontsize=10.5, color=GAIN, fontweight="bold")
            ax.text(b + (0.3 if b >= 0 else -0.3), yi - h / 2, money(b), va="center", ha="left" if b >= 0 else "right", fontsize=10.5, color=MUTED)
        ax.axvline(0, color=INK, lw=1)
        ax.set_xlim(-6.5, 13)
        ax.set_yticks(y, [n for _, n in LEV] if (m or k == 0) else [""] * len(LEV), fontsize=11)
        ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False); ax.set_xticks([])
        ax.set_title(name, loc="left", fontsize=12.5, fontweight="bold")
        if k == 0:
            ax.legend(frameon=False, fontsize=10.5, loc="lower right", handlelength=1.2)
    save(fig, "ladder" + ("_m" if m else ""))


# 3. platform data versus stores' own histories, one dot per fitted version
def versions(m=False):
    fig, ax = plt.subplots(figsize=(5.2, 5.2) if m else (7.4, 5.0))
    lim = (-3, 120)
    ax.set_xscale("symlog", linthresh=3); ax.set_yscale("symlog", linthresh=3)
    xs = np.array([-3, 120])
    ax.fill_between([-3, 120], [-3, 120], [120, 120], color="#f5f6f7", zorder=0)
    ax.plot(xs, xs, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(-2.6, 100, "above the dashed line, platform data\nwould help shoppers more:\nno version lands here", fontsize=10, color=MUTED, va="top")
    for (key, name), mk in zip(SITES, ["o", "s"]):
        o, p = np.array(V[key]["own"]), np.array(V[key]["platform"])
        ax.scatter(o, p, s=34, marker=mk, color=GAIN if key == "east_harlem" else "white", edgecolors=GAIN, linewidths=1.3, zorder=3,
                   label=f"{name} ({int((p < o).sum())} of {len(o)} below the line)")
    ticks = [0, 3, 10, 30, 100]
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
        a.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("shopper gain with each store's own history, $ a year")
    ax.set_ylabel("shopper gain with platform data, $ a year")
    ax.legend(frameon=False, fontsize=10, loc="lower right", handletextpad=0.3)
    save(fig, "versions" + ("_m" if m else ""))


# 4. how tight the anonymity floor is: best-fitting version, own histories, 10% anonymous
def sweep(m=False):
    fig, ax = plt.subplots(figsize=(5.2, 4.9) if m else (9.6, 4.3))
    for (key, name), ls, mk in zip(SITES, ["-", "--"], ["o", "s"]):
        r = SW[f"{key}|own"]
        x = [100 * q["share"] for q in r]
        ax.plot(x, [q["anon"] for q in r], ls, color=LOSS, lw=2.3, marker=mk, ms=6)
        ax.plot(x, [q["ident"] for q in r], ls, color=GAIN, lw=2.3, marker=mk, ms=6)
    ax.axhline(0, color=INK, lw=0.9)
    ax.axvline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(51.5, -182, "median floor:\nhalf of sales at\nthe posted price", fontsize=9.5, color=MUTED, va="bottom")
    ax.text(98.5, -122, "discounts\nonly", fontsize=9.5, color=MUTED, va="bottom", ha="right")
    ea, ha = SW["east_harlem|own"], SW["hunts_point|own"]
    ax.text(13, -100, "people who stay\nanonymous", color=LOSS, fontsize=11, fontweight="bold", va="top")
    ax.text(9, 42, "tracked shoppers", color=GAIN, fontsize=11, fontweight="bold", va="top")
    ax.plot([], [], "-", color=INK, lw=2, label="East Harlem"); ax.plot([], [], "--", color=INK, lw=2, label="Hunts Point")
    ax.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0.0, 0.02))
    ax.set_xticks([10, 25, 50, 75, 100], ["10%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(5, 104); ax.set_ylim(-190, 48)
    ax.set_xlabel("share of a store's sales that may be sold below its posted price")
    ax.set_ylabel("$ a year vs. a ban")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: money(v) if v else "$0"))
    save(fig, "sweep" + ("_m" if m else ""))


# 5. the pricing bots (two-store lab market, one price for all, 1,000 runs)
def bots(m=False):
    u = B["uniform"]
    pn, pm = u["nash_profit"], u["joint_profit"]
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.2) if m else (9.6, 3.0), gridspec_kw=dict(hspace=1.25 if m else 1.0))
    rows = [("Price", u["nash_price"], u["joint_price"], u["price"], lambda v: f"${v:.2f}", (98, 120)),
            ("Profit per shopper", pn, pm, [pn + c * (pm - pn) for c in u["collusion"]], lambda v: f"${v:.2f}", (9.7, 12.75))]
    for ax, (lab, a, b, q, fmt, lim) in zip(axes, rows):
        ax.plot(lim, [0, 0], color=LINE, lw=6, solid_capstyle="round", zorder=0)
        ax.plot([q[0], q[2]], [0, 0], color=LOSS, lw=6, alpha=0.35, solid_capstyle="butt", zorder=1)
        ax.scatter([a], [0], s=90, facecolor="white", edgecolor=INK, lw=1.5, zorder=3)
        ax.scatter([b], [0], s=90, marker="X", color=INK, zorder=3)
        ax.scatter([q[1]], [0], s=110, color=LOSS, zorder=4)
        ax.text(a, 0.55, f"competitive\n{fmt(a)}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.text(b, 0.55, f"cartel\n{fmt(b)}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.text(q[1], -0.6, f"the bots: {fmt(q[1])}" + (f"\n{100 * u['collusion'][1]:.0f}% of the way" if lab.startswith("Profit") else ""),
                ha="center", va="top", fontsize=10, color=LOSS, fontweight="bold")
        ax.set_xlim(*lim); ax.set_ylim(-2.1, 2.9)
        ax.set_title(lab, loc="left", fontsize=11.5, fontweight="bold", pad=2)
        ax.axis("off")
    save(fig, "bots" + ("_m" if m else ""))


for f in (hero, ladder, versions, sweep, bots):
    f(); f(m=True)
print(sorted(p.name for p in OUT.glob("*.svg")))
