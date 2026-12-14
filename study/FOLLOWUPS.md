# Two follow-ups, scoped but not built

Neither is in the model yet. This note says what each would test, what it would need, and what would count as a result.

## 1. A category shoppers can substitute away from

**What the model assumes now.** Every household buys one standard $100 basket a week. Its only choices are which store to visit, or whether to shop elsewhere (the outside option). So the only ways to escape a high personal price or a raised shelf price are to switch stores or leave. Inside a store, nobody can trade down.

**What a substitution category would test.**

- *The discounts-only carve-out.* Today, anonymous shoppers who face a raised shelf price can only switch stores. With a close substitute inside the store, such as a store brand beside a national brand, some of them would trade down instead. That limits how far a store can raise the posted price before it loses those sales. The test is whether the shelf-price rise (3 to 4% now) and the cost to people who opt out shrink, and by how much, once substitution is allowed.
- *How much personal prices extract.* A store that knows a household readily trades down can extract less from it. If the households that trade down most easily are also lower-income, the progressive pattern with stores' own records could strengthen. If it is the other way round, the pattern could weaken.
- *Targeting.* Real personalization mostly works through coupons on branded items. A two-good basket lets the model ask whether stores would put personal discounts on the good with the closer substitute.

**Smallest version.** Split the basket into a fixed part and one category with two variants (branded, store brand), linked by a nested-logit or CES substitution parameter. Stores personalize the branded variant's price, or both. Everything else stays as it is.

**What it needs.**

- A within-category substitution elasticity, ideally by income. Household scanner panels (Nielsen Homescan/NielsenIQ, Circana) are the usual source. These are licensed data. Published elasticity estimates could serve as documented ranges if their categories match.
- Store-brand price gaps by category. Retail scanner data give these.
- A decision on which category. Staples with strong private labels (milk, eggs, bread, canned goods) give the clearest test.

If no category-level estimate suits these neighborhoods, the elasticity becomes one more scenario axis, labeled as such, like the stress values of γ in this study.

**What would count as a result.** The question is whether either of the two direction results changes once substitution is allowed: that a discounts-only rule charges the people who opt out, and that shared data helps shoppers less than stores' own records. Sign changes matter more than magnitudes. Because the model already varies loyalty, the cleanest design reruns the fitted-range part of the grid with substitution on and off, using matched seeds.

## 2. An independent benchmark for store switching

**Why it matters.** Store loyalty (ξ sd) drives the size of every gain in this study, and the five calibration targets barely constrain it. Calibration used FoodAPS (how far households travel past their nearest store) and ERS statistics. An independent check would need statistics on repeat shopping or store switching that are not derived from those sources.

**Candidates read in full.**

- **[Popkowski Leszczyc & Timmermans 1997](https://doi.org/10.1023/A:1007910503617)**, *Store-switching behavior*, Marketing Letters. A.C. Nielsen scanner panel: 1,438 households and about 247,000 shopping trips in Springfield, Missouri, 1986–1988, across 21 grocery stores in 5 chains that make up about 80% of local grocery sales.
  - About 43% of trips returned to the same store as the previous trip.
  - About 50% went to a different chain.
  - About 31% were small fill-in trips.
  - Higher-income households and more frequent shoppers switched more.
- **[Rhee & Bell 2002](https://doi.org/10.1016/S0022-4359%2802%2900099-4)**, *The inter-store mobility of supermarket shoppers*, Journal of Retailing. Stanford/IRI Market Basket panel: 548 households, about 89,000 trips over 104 weeks, five local supermarkets, 1991–1993.
  - Main store each week = the store with the most spending that week. It took about 94% of spending.
  - The weekly main store changed in 18.3% of consecutive weeks.
  - About 30% of households never changed main store over two years.
  - Households spending more per trip changed less often.

**How these compare with the model.** In the model a household makes one trip a week. Each trip goes to one of its 8 nearest full-service stores or "elsewhere", drawn independently each week from fixed probabilities: there is no habit or state dependence. Two quantities can be computed from it without refitting anything (`study.py benchmark`, `study/repeat_shopping.csv`):

- the probability that two consecutive trips to considered stores go to the same store;
- the share of a household's 26-week trips at its top store.

The two benchmarks do not measure the same thing as the model, or as each other:

- Popkowski Leszczyc & Timmermans count every trip, fill-in trips included. The model's trip is a full weekly basket.
- Rhee & Bell's "main store" is defined weekly by spending. With one or two trips a week, a weekly main-store change rate is not a trip-to-trip switch rate.
- Their implied persistence differs a lot: about 43% repeat per trip against about 82% weekly main-store persistence. How switching is defined moves the number more than any model difference would.
- Both are single, mostly car-oriented US markets from the late 1980s and early 1990s, with 5 to 21 stores. East Harlem and Hunts Point are dense, walkable, 2020s New York neighborhoods with 29 and 12 full-service stores and many households without cars.
- Neither paper reports results by income band comparable with the model's quintiles.

**What the model implies** (seed 7, under the ban; `study/repeat_shopping.csv`). The repeat-trip probability depends almost entirely on loyalty, and hardly at all on γ. In East Harlem / Hunts Point:

| Loyalty spread (ξ sd) | 0.1 | 0.3 | 0.6 | 0.9 | 1.4 | 2.0 | 2.8 |
|---|---|---|---|---|---|---|---|
| Next trip to the same store | 0.17 / 0.16 | 0.18 / 0.16 | 0.20 / 0.19 | 0.25 / 0.24 | 0.35 / 0.34 | 0.46 / 0.47 | 0.59 / 0.60 |
| Households with most of their trips at one store (γ = 0.034) | 0.05 / 0.02 | 0.07 / 0.03 | 0.11 / 0.08 | 0.21 / 0.20 | 0.40 / 0.40 | 0.60 / 0.61 | 0.74 / 0.78 |

- The best-fitting version (ξ sd 0.9) implies about a 25% repeat-trip rate. That is below Popkowski Leszczyc & Timmermans' 43%.
- The model reaches 43% only at a loyalty spread of about 1.8, inside the fitted range but in its upper part.
- No grid point comes near Rhee & Bell's 82% weekly persistence. The model's trips carry no habit from one week to the next, so persistence that comes from habit can only show up as a larger loyalty spread.

**Conclusion.** There is no credible benchmark here that is comparable enough to validate the model's loyalty parameter, and this study does not claim one. If the two figures bear on the model at all, they lean against the weak-loyalty end of the fitted range (ξ sd 0.6 or less, where under 20% of trips repeat), not toward rejecting the model. The weak-loyalty end is where the shopper gains are smallest and where most of the unresolved signs in this study sit. That lean is a reason to weight the upper part of the fitted range somewhat more, not evidence that it is correct.

A stronger benchmark would be a recent household panel covering New York City (NielsenIQ Homescan or Circana, both licensed) or loyalty-card records from a store in the study areas. With either, the model's trip definition could be matched (full-basket trips only, the same store set). The repeat-trip rate, ideally by income band, would then be held out from calibration and compared.
