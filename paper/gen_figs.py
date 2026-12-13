"""Generate figure code and data for the paper from model outputs."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os
U = os.environ.get("ABM_ROOT", "..") + "/"   # repository root (run from paper/)
D = json.load(open(U + "page/data.json")); MAC = json.load(open(U + "model/paper_macro.json"))
OTH = json.load(open(U + "model/paper_other.json")); POST = json.load(open(U + "model/posterior.json"))
R = D["model"]["runs"]; SITES = {"east_harlem": "East Harlem", "hunts_point": "Hunts Point"}
LEV = [("neighborhood", "Address only"), ("own", "Own purchase history"), ("platform", "Platform data"), ("full", "Everything")]
out = {}

# ---- Fig: data ladder (forest plot) ----
rows = []
for li, (l, name) in enumerate(LEV):
    for si, s in enumerate(SITES):
        b = R[f"{s}|allow|{l}|0.1"]["dcs"]; y = 4 - li + (0.15 if si == 0 else -0.15)
        rows.append((si, y, b))
pl = []
for si in (0, 1):
    pts = " ".join(f"({b[1]},{y}) +- ({0},{0})" for s_, y, b in rows if s_ == si)
    err = " ".join(f"({b[1]},{y}) -= ({b[1]-b[0]},0) += ({b[2]-b[1]},0)" for s_, y, b in rows if s_ == si)
    pl.append(err)
open("figs/ladder.tex", "w").write(r"""\begin{tikzpicture}
\begin{axis}[brief, width=0.76\linewidth, height=6.2cm, xmin=-20, xmax=100, ymin=0.4, ymax=4.6,
 ytick={1,2,3,4}, yticklabels={Everything, Platform data, Own purchase history, Address only}, xlabel={Change in shopper welfare, \$ per household per year (vs.\ a ban)},
 legend pos=south east, ymajorgrids=false]
\addplot[only marks, mark=*, color=Gain, mark size=2.4pt, error bars/.cd, x dir=both, x explicit, error bar style={line width=1.4pt}] coordinates {""" + pl[0] + r"""};
\addplot[only marks, mark=square*, color=Loss, mark size=2.2pt, error bars/.cd, x dir=both, x explicit, error bar style={line width=1.4pt}] coordinates {""" + pl[1] + r"""};
\draw[Ink, line width=0.8pt] (axis cs:0,0.4) -- (axis cs:0,4.6);
\legend{East Harlem, Hunts Point}
\end{axis}\end{tikzpicture}""")
out["ladder"] = {f"{s}|{l}": R[f"{s}|allow|{l}|0.1"]["dcs"] for s in SITES for l, _ in LEV}
out["ladder_profit"] = {f"{s}|{l}": R[f"{s}|allow|{l}|0.1"]["dprofit"] for s in SITES for l, _ in LEV}

out["quint"] = {f"{s}|{l}": R[f"{s}|allow|{l}|0.1"]["q"] for s in SITES for l in ("own", "platform", "full")}

# ---- Fig: the income-effect flip ----
g0 = POST["accepted"][0]["params"]["gamma"]; C = D["robust"]["checks"]["res"]["baseline"]; W = D["whatif"]
flip = {}
for s in SITES:
    xs = [(g0, C[s]["platform data, shoppers"], C[s]["platform data, stores"])] + \
         [(float(g), W[g]["runs"][f"{s}|allow|platform|0.1"]["dcs"], W[g]["runs"][f"{s}|allow|platform|0.1"]["dprofit"]) for g in ("0.15", "0.3", "0.5")]
    flip[s] = xs
out["flip"] = flip; out["gamma_fit_central"] = g0
open("figs/flip.tex", "w").write(r"""\begin{tikzpicture}
\begin{axis}[brief, width=0.9\linewidth, height=6.2cm, xmin=0, xmax=0.55, ymin=-120, ymax=40,
 xlabel={$\gamma$: how fast price sensitivity falls with income}, ylabel={Shoppers, \$ per household per year},
 legend pos=south west, xtick={0,0.1,0.2,0.3,0.4,0.5}, xticklabel style={/pgf/number format/fixed}, scaled x ticks=false]
\draw[Slate, dashed, line width=0.8pt] (axis cs:""" + f"{g0:.3f}" + r""",-120) -- (axis cs:""" + f"{g0:.3f}" + r""",40) node[pos=0.97, anchor=west, font=\scriptsize, text=Slate] {as fitted};
\addplot[color=Gain, mark=*] coordinates {""" + " ".join(f"({g},{v})" for g, v, _ in flip["east_harlem"]) + r"""};
\addplot[color=Loss, mark=square*] coordinates {""" + " ".join(f"({g},{v})" for g, v, _ in flip["hunts_point"]) + r"""};
\draw[Ink, line width=0.8pt] (axis cs:0,0) -- (axis cs:0.55,0);
\legend{East Harlem, Hunts Point}
\end{axis}\end{tikzpicture}""")

# ---- Fig: bots learning path ----
bp = OTH["botpath"]; BB = D["bots"]
MK = [("uniform", "One price\\\\for all"), ("low-value third", "Low-value\\\\third"), ("middle third", "Middle\\\\third"), ("high-value third", "High-value\\\\third")]
pts_b = " ".join(f"({i+1},{BB[k]['price'][1]}) -= (0,{BB[k]['price'][1]-BB[k]['price'][0]:.2f}) += (0,{BB[k]['price'][2]-BB[k]['price'][1]:.2f})" for i, (k, _) in enumerate(MK))
open("figs/bots.tex", "w").write(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.5cm}, brief, height=6.0cm]
\nextgroupplot[width=0.54\linewidth, xmin=0, xmax=2, ymin=94, ymax=138, xlabel={Periods of play (millions)}, ylabel={Price, \$}, title={(a) One learning run, one price for all},
 legend style={at={(0.02,0.98)}, anchor=north west, font=\scriptsize}]
\addplot[color=Loss, line width=1.4pt] coordinates {""" + " ".join(f"({t/1e6:.3f},{p})" for t, p in bp["path"]) + r"""};
\addplot[Ink, dashed, line width=1pt, domain=0:2] {""" + f"{bp['nash']:.2f}" + r"""};
\addplot[Ink, dotted, line width=1.2pt, domain=0:2] {""" + f"{bp['joint']:.2f}" + r"""};
\legend{Price the algorithms charge, Competitive price, Collusive price}
\nextgroupplot[width=0.47\linewidth, xmin=0.5, xmax=4.5, ymin=94, ymax=138, xtick={1,2,3,4}, xticklabels={""" + ",".join("{" + n + "}" for _, n in MK) + r"""},
 xticklabel style={align=center, font=\scriptsize}, title={(b) Where 1,000 runs settle (10th--90th percentile)}, xmajorgrids=false,
 legend style={at={(0.5,0.98)}, anchor=north, font=\scriptsize}, legend columns=3]
\addplot[only marks, mark=*, color=Loss, mark size=2.6pt, error bars/.cd, y dir=both, y explicit, error bar style={line width=1.4pt}] coordinates {""" + pts_b + r"""};
\addplot[only marks, mark=o, color=Ink, mark size=2.6pt, line width=1pt] coordinates {""" + " ".join(f"({i+1},{BB[k]['nash_price']})" for i, (k, _) in enumerate(MK)) + r"""};
\addplot[only marks, mark=x, color=Ink, mark size=3.2pt, line width=1.2pt] coordinates {""" + " ".join(f"({i+1},{BB[k]['joint_price']})" for i, (k, _) in enumerate(MK)) + r"""};
\legend{Learned price, Competitive, Collusive}
\end{groupplot}\end{tikzpicture}""")
out["bots"] = {k: D["bots"][k] for k in ("uniform", "low-value third", "middle third", "high-value third")}

# ---- Fig: elasticity illusion ----
il = OTH["illusion"]
x = np.array([p for p, q in il["points"]]); y = np.array([q for p, q in il["points"]])
out["illusion_slope_points"] = float(np.polyfit(np.log(x), np.log(y), 1)[0]); out["illusion_store"] = il["store"]

out["macro"] = MAC


# ---- Fig: how tight must the anonymity floor be? ----
SW = json.load(open(U + "model/sweep_floor.json"))
def line(key, f): return " ".join(f"({100*r['share']:.0f},{r[f]})" for r in SW[key])
open("figs/sweep.tex", "w").write(r"""\begin{tikzpicture}
\begin{axis}[brief, width=0.86\linewidth, height=6.2cm, xmin=5, xmax=105, ymin=-160, ymax=50, xtick={10,25,50,75,100},
 xticklabels={10\%,25\%,50\%,75\%,{100\% (discounts only)}}, xlabel={Share of a store's sales that may be sold below the posted price},
 ylabel={\$ per household per year}, legend style={at={(0.02,0.02)}, anchor=south west, font=\scriptsize}, legend columns=2]
\addplot[Loss, mark=*] coordinates {""" + line("east_harlem|own", "anon") + r"""};
\addplot[Loss, dashed, mark=square*] coordinates {""" + line("hunts_point|own", "anon") + r"""};
\addplot[Gain, mark=*] coordinates {""" + line("east_harlem|own", "ident") + r"""};
\addplot[Gain, dashed, mark=square*] coordinates {""" + line("hunts_point|own", "ident") + r"""};
\draw[Ink, line width=0.8pt] (axis cs:5,0) -- (axis cs:105,0);
\draw[Slate, dashed, line width=0.8pt] (axis cs:50,-160) -- (axis cs:50,50) node[pos=0.96, anchor=west, font=\scriptsize, text=Slate] {floor at the median};
\legend{{Anonymous, East Harlem}, {Anonymous, Hunts Point}, {Tracked, East Harlem}, {Tracked, Hunts Point}}
\end{axis}\end{tikzpicture}""")
out["sweep"] = SW

# ---- numbers for the text ----
for k in ("floor|own|0.1", "floor|full|0.1", "floor|own|0.4", "allow|own|0.1", "allow|platform|0.1", "allow|full|0.1", "discount|own|0.1", "discount|full|0.1", "allow|own|0.4", "discount|own|0.4", "discount|neighborhood|0.1", "allow|neighborhood|0.1"):
    for s in SITES:
        r = R[f"{s}|{k}"]; out[f"{s}|{k}"] = {f: r[f] for f in ("dcs", "dprofit", "dtotal", "anon", "ident", "car", "nocar", "spread", "el_true", "el_naive", "winners", "losers")}
out["calib"] = D["calib"]; out["shares"] = OTH["shares"]; out["checks"] = D["robust"]["checks"]; out["prcc"] = D["robust"]["prcc"]["prcc"]
json.dump(out, open("numbers.json", "w"), indent=0)
print("ok")
