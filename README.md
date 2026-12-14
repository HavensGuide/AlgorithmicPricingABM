# Personalized pricing simulation

An agent-based model of personalized ("surveillance") pricing in grocery retail, built
on two real New York neighborhoods: East Harlem (29 full-service stores) and Hunts
Point (12). It asks the question behind the 2026 state bills: when stores set each
shopper's price from personal data, who pays more, who pays less, and what do bans,
discounts-only rules and labels change?

Open `personalized-pricing-simulation.html` in any browser; it runs offline. The
earlier two-store lab model is `personalized-pricing-lab-v1.html`.

## Model v2 (main)

`model/model2.py`, data from `data/prep.py`.

- **Households** are drawn from each census tract's income distribution (ACS B19001)
  and car ownership (ACS B08201) and placed in their tract. **Stores** are full-service
  groceries of at least 7,500 sq ft in the NYS Retail Food Stores list (pharmacies,
  warehouses and bakeries removed).
- Each household considers its 8 nearest stores or shops elsewhere. A weekly trip's
  appeal: basket value + pull of store size + a lasting hidden taste for each store
  − travel cost (walking costs more than driving) − price × price sensitivity, which
  can fall with income; plus logit noise.
- **What stores know is a ladder**, not a dial: address only; their own 26-week purchase
  history; a platform's history across every store; or everything. Histories are
  simulated under the ban and stores update beliefs by Bayes' rule (importance weights
  on a Sobol set of draws from the tract prior), so what data reveals emerges from
  shopping behaviour. Anonymous shoppers (no card, app or tracking) pay the posted price.
- **Policies**: ban (one posted price per store), allowed (personal prices for identified
  shoppers), discounts only (personal prices may not exceed the posted price).
  Prices are a Nash equilibrium (damped Jacobi iteration with Newton steps).

A fourth rule, the **anonymity floor**, keeps the discounts-only rule but caps
discounts at a share of each store's expected sales (default 50%, which makes the
posted price no higher than the median price paid). Stores discount the
households whose best price is furthest below the posted price first.
With 10% anonymous shoppers it cuts their losses under the plain discounts rule
by almost half (East Harlem, own data: -$131 to -$72 a year). A 25% cap cuts them
by about four-fifths, while tracked shoppers keep about 40% of their discounts.

### Fitted, not set by hand

`model/calibrate2.py` fits 8 parameters by approximate Bayesian computation (two rounds)
to five targets, and keeps the 32 best-fitting parameter sets. Every result is reported
as a median with a 10-90% band across them.

| Target | Value | Source |
|---|---|---|
| Basket price | $100 at $75 cost | 25% gross margin |
| Share of baskets at these stores | 68% | ERS: supermarkets take 65-71% of at-home food spending |
| Primary-store distance / nearest | 1.7 | FoodAPS: SNAP households, 3.36 vs 1.96 miles |
| Income gap in that share | +5.4 points | ERS: 65.4% (<$12k) vs 70.8% ($100k+) |
| Car gap, low-income households | −11 points | ERS FoodAPS: 74% vs 85% visit a large grocer weekly |

### Findings (East Harlem, 10% anonymous; $ per household per year vs a ban)

- Address-only pricing changes little. With stores' own purchase histories, the median
  shopper gains about $10 (likely $0 to $76) and stores lose about $4: stores poach each
  other's regulars with discounts. Hidden store loyalty drives the size (rank
  correlation about 0.9).
- **Who holds the data matters.** Platform data (every store sees the full history)
  helps shoppers less than stores' own histories in every fitted version: about $6,
  with stores gaining about $1. When every store learns the same thing, there is
  less to compete over.
- With full data, prices track ability to pay: the poorest fifth gains about $83 and
  the richest fifth loses about $49.
- **Discounts only has a side effect**: stores raise the posted price to loosen the cap,
  so anonymous shoppers pay $131-167 more a year (Hunts Point: $125-151).
- **The decisive unknown is how price sensitivity varies with income.** The targets above
  identify it only weakly (fitted near zero). With a strong income effect (gamma = 0.5,
  refitted), platform data flips: shoppers lose about $70 and stores gain about $110.
- Demand estimated from personalized sales data appears to rise with price, because
  the households charged most are those nearest the store and keenest to buy.
- **Learning bots** (`model/bots.py`, Q-learning after Calvano et al. 2020) in the
  two-store lab market settle 86% of the way from the competitive to the fully collusive
  outcome without communicating (median of 1,000 runs; the least collusive run got 21%
  of the way); with prices by shopper third, the high-value third pays about $121
  against a competitive $104.

### Robustness (`model/robust2.py`)

Partial rank correlations of each result with each parameter across the fitted sets;
structural checks (4 or 12 stores considered, 4 or 52 weeks of history, gamma = 0.5) and
numerical checks (2,000 households, other seeds: household results move by up to $4).

`model/convergence.py` checks the two numerical approximations. Stores' beliefs use
4,096 prior draws: from 4,096 to 8,192, results move by under $2, except platform
results under a strong income effect (up to $5, since a platform's sharp beliefs rest on
about 30 effective draws). Floor runs stop at 300 iterations; running them to 1,500
changes no result by more than $0.02.

### Sensitivity study (`model/study.py`, results in `study/`)

A conditional policy exercise within this model family, not a forecast. It covers:

- a joint map of store loyalty × income effect (84 refitted points, 3 seeds), with zero-gain boundaries and unresolved signs flagged;
- an opt-out stress test: who opts out at a fixed 10%, and how many opt out;
- scoping for two follow-ups.

Read `study/REPORT.md` for results and `study/WORDING.md` for suggested text changes.

```
cd model && ABM_THREADS=1 ABM_WORKERS=2 python study.py all     # about 3 hours on 2 cores; resumable
```

### Run it

```
pip install -r requirements.txt
cd data && python prep.py && python shapes.py && cd ../model        # raw files listed in prep.py go in data/raw/
python calibrate2.py 1 && python calibrate2.py 2   # writes posterior.json
cd .. && python run_all.py                       # everything below, resumable; log in logs/run_all.log
```

`run_all.py` runs, in order: the 32 fitted sets x 2 neighborhoods (`run2.py`: main
scenarios, extra anonymous shares with `ANON=0.0,0.2,0.6 TAG=x`, anonymity floor with
`POLS=floor ANON=0.1,0.4 TAG=fl`), `run2.py merge`, `sweep_floor.py`, `whatif.py`,
`robust2.py`, `analysis_paper.py`, `convergence.py`, `bots.py 1000`, `make_page_data.py`
and `build_page.py`. With Numba installed the belief calculations are compiled; the
whole run takes a few hours on a laptop (`ABM_WORKERS` sets the number of processes).

**December 2026 rerun.** Earlier results used 128 belief draws, which turned out to be
too few: stores misjudged demand and set personal prices too low, overstating shoppers'
gains (most for platform data). Everything was rerun with 4,096 draws and the bots with
1,000 runs instead of 12; the paper, page and numbers above reflect the rerun.

---

## Website

`site/` is the public-facing version, served as a static folder (Vercel `outputDirectory`
in `vercel.json`, no build step):

- `site/index.html`: the essay, *When the store knows who you are* (written by hand)
- `site/simulation.html`: the interactive simulation with a link back to the essay (`build_site.py`)
- `site/img/*.svg`: the essay's figures, desktop and `_m` phone versions (`site_figs.py`)

```
cd model && python versions.py && cd ..    # per-version results for the figures (after run2.py)
python site_figs.py && python build_site.py
```

To preview, serve the folder (`cd site && python -m http.server`) or run `vercel dev`.
`.vercel/` and `.env*` are git-ignored.

## Paper

`paper/` holds the policy brief and model documentation, *A Ban Is Not Enough*
(LaTeX source and compiled PDF). Every dollar figure in it is a simulation result
from the files in `model/`; observed evidence is cited as such. To rebuild the
figures and PDF after rerunning the model:

```
cd paper
python gen_figs.py           # reads ../page/data.json and ../model/*.json
xelatex main.tex && xelatex main.tex
```

Raw public inputs (ACS tables, census tract shapes, New York State retail food
store list) are in `data/raw/`; `data/prep.py` and `data/shapes.py` rebuild the
processed site and map files from them.

## Lab model v1 (two stores, stylized)

An agent-based model of personalized ("surveillance") pricing in grocery retail. It
asks the question behind the 2026 state bills: when stores set each shopper's price
from personal data, who pays more, who pays less, and does competition change the
answer?

Open `personalized-pricing-lab-v1.html` in any browser. It runs offline with all
results built in.

### What it finds

Money is dollars per year for a household spending about $100 a week on groceries,
compared with a ban on personalized pricing. Data quality is 100% unless noted.

| Market | Data shows | Shoppers | Store profits |
|---|---|---|---|
| One store | what shoppers will pay | −$42 | +$110 |
| One store | that and store loyalty | −$73 | +$191 |
| Two stores | what shoppers will pay | −$31 | +$60 |
| Two stores | that and store loyalty | +$105 | −$82 |
| Four stores | that and store loyalty | +$49 | −$61 |

- Without competition, data moves money from shoppers to the store. The average price
  barely changes; who pays it does. The poorest fifth gains and the richest fifth loses.
- With competition, the answer depends on what the data reveals. If stores can see who
  is loyal to a rival, they poach those shoppers with discounts and competition
  intensifies shopper by shopper (Thisse and Vives, 1988). If they only see who will
  pay more, they all charge those shoppers more.
- A disclosure label helps only shoppers who act on it, and blocking tracking costs
  them the targeted discounts when competition makes data work for shoppers.
- A store estimating demand from its own personalized sales finds it barely falling,
  or even rising, with price (about +7 against a true −4.7): personalization corrupts
  the elasticities analysts and regulators measure.

### How it works

`model/model.py`

- 4,000 households choose one store or shop elsewhere (logit choice). Value of buying
  at store j: basket value (correlated with income) + loyalty to j − price.
- Stores that buy data see a noisy signal of each shopper's traits. Data quality q is
  the share of the variation the signal explains (an R-squared).
- Stores with data set a personal price per shopper that maximizes expected profit
  given rivals' prices (Newton steps, one store at a time); stores without data, or
  under a ban, set one price against the shopper distribution. Prices are a Nash
  equilibrium.
- Posterior beliefs use one shared scrambled Sobol set of 128 draws, so a store with
  no data prices everyone alike and q → 0 reproduces the ban exactly.

`model/calibrate.py` sets taste noise and mean basket value so that with two stores
and a ban the basket sells for $100 at a 25% gross margin and 80% of shoppers buy from
the two stores. Check: at moderate data quality the price spread for the same basket
(5th to 95th percentile) is 10 to 25%, in line with the gaps of up to 23% Consumer
Reports and Groundwork Collaborative found on Instacart (December 2025).

### Run it

```
pip install -r requirements.txt
cd model
python calibrate.py                      # writes params.json
for s in 1 2 3 4; do for a in equal leader; do for r in both value; do
  python run.py $s $a $r; done; done; done
python run.py merge                      # writes data.json
cd .. && python build_page.py            # writes personalized-pricing-lab-v1.html
```

The page source is `page/index.html`; it reads `data.json` when served, or the data
inlined by `build_page.py`.

### Limits

A stylized model for comparing policies, not a forecast. It leaves out fixed costs,
store entry and exit, coupons and loyalty programs, and dynamic learning. Collusion
between pricing algorithms is in `model/bots.py`. Differences under about $15 a year are
numerical noise.
