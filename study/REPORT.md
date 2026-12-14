# Sensitivity study: where shopper gains flip, and who pays when people opt out

This is a conditional policy exercise inside one model family (model v2, the model behind *A Ban Is Not Enough*). It asks which of the paper's results hold across the assumptions the data cannot pin down, and which change sign. Nothing here is re-estimated or observed. The numbers are not forecasts for East Harlem or Hunts Point. Every dollar figure is simulated, per household per year, per $100 of weekly grocery spending, compared with a ban on personal prices, and is illustrative.

## How to reproduce

```
cd model
ABM_THREADS=1 ABM_WORKERS=2 python study.py all
```

- This runs, in order: `reproduce`, `grid`, `optout`, `tables`, `summary`, `benchmark`, `figures`.
- On 2 cores the grid and the opt-out runs took about 90 minutes each. They ran side by side here, so the whole run took about 3 hours.
- Finished runs are cached in `study/_cache/` (git-ignored), so the command can resume.
- Every assumption and seed is listed in the docstring at the top of `model/study.py`. In short:
  - **Base:** the best-fitting of the 32 fitted versions, with 4,096 belief draws, as in the paper.
  - **Seeds:** 7 (the paper's), 8 and 9. A seed fixes the households, their tastes, the stores' prior draws, the purchase histories and the opt-out draw. Within a seed, every policy sees the same households (matched comparisons).
  - **Grid:** store-loyalty spread (ξ sd) × income effect (γ), with α₀ and v₀ refitted at every point so a ban still gives a $100 price and a 68% inside share.
  - **Labels:**
    - "Fitted range" = the 10th–90th percentile of the 32 versions (ξ sd 0.27–2.03, γ 0.009–0.072). Everything else is a stress scenario.
    - "Within calibration" = the point's distance to the five targets is no worse than the worst accepted version's (1.706).
    - No outside estimate of either parameter for grocery shoppers was used.
  - **Opt-out:** households opt out by a score ρ·(normal score of a trait's rank) + √(1−ρ²)·(own random draw). ρ = 0 is random. Exactly the stated share opts out.

The model change is one optional argument, `optout=`, in `Site.solve` (model2.py). When the argument is left out, results are unchanged: the best-fitting version's 32 saved results rerun to within $0.0000. A mask equal to the random draw gives identical prices.

## What existed before, and what this adds

| Existing check | What it varies | What this study adds |
|---|---|---|
| 32 fitted versions; partial rank correlations (`robust2.py`) | All 8 parameters together, inside the accepted set | Varies loyalty and the income effect *jointly* and *beyond* the accepted set, with labels |
| Strong income effect refits (`whatif.py`, robust table) | γ = 0.15, 0.3, 0.5 at the best fit's loyalty only | The same refit method at 12 γ × 7 loyalty values; zero-gain boundaries |
| Seeds 8, 9; 2,000 households; 4 or 12 stores; 4 or 52 weeks | Numerical and structural choices, best fit only | 3 seeds at every grid point, used to separate noise from sensitivity |
| Belief draws 1,024–8,192 (`convergence.py`) | Numerical accuracy | Used to set the noise threshold for shared-data results ($5) |
| Anonymous share 0–60% (random); floor tightness (`sweep_floor.py`) | How many opt out, at random | *Who* opts out at a fixed 10%, and how many opt out when it is not random |

The reproduction: the best-fitting version's 32 headline results rerun exactly, and the 24 published 32-version medians recompute from the per-version files to within $0.05 (`study/reproduce.json`).

## Results summary

### Holds across every specification tested

These hold within this model family, not as facts about stores.

1. **Shared data helps shoppers less than stores' own records.**
   - At every one of the 84 loyalty × income-effect points, in both neighborhoods, the average shopper gains less with shared (platform) data than with own records. The gap is $1–$22 a year inside the fitted range and up to $112 in the stress scenarios.
   - At weak loyalty (ξ sd ≤ 0.6) the gap is only $1–$5. There it is within the $5 draw-error threshold, so its size is not resolved, though its sign agrees across seeds in all but one cell.
   - Stores do better with shared data than with own records at every point, by $4 to $130.
2. **Personal pricing is progressive in the model.** In every grid cell but one, the poorest fifth gains more than the richest fifth: 167 of 168 cells with own records, 168 of 168 with shared data. The poorest fifth's average gain is positive in all of them. Where personalization leaves the average shopper worse off (a strong income effect), the loss falls on better-off households and goes to stores.
3. **Under a discounts-only rule, the people who opt out pay.**
   - Opt-outs lose in all 32 fitted versions under every opt-out pattern tested, in both neighborhoods (320 of 320).
   - They also lose in every best-fit run with strongly sorted opt-out (ρ = 0.9) and under the median floor.
   - Posted prices rise in every one of those runs.

### Changes sign, or depends heavily on assumptions

4. **Whether personal pricing helps the average shopper at all.**
   - *Own-store records.* The gain is positive everywhere in the fitted range: about $2 to $55 in East Harlem and $1 to $43 in Hunts Point, almost all of the spread coming from loyalty. It turns into a resolved loss only in stress scenarios that combine weak loyalty (ξ sd ≤ 0.6) with γ ≥ 0.2. The zero crossings sit at γ ≈ 0.11–0.25 in East Harlem and 0.12–0.42 in Hunts Point, moving up as loyalty rises.
   - *Shared data.* The crossing moves with loyalty:

     | Loyalty (ξ sd) | 0.1 | 0.3 | 0.6 | 0.9 | 1.4 | 2.0 | 2.8 |
     |---|---|---|---|---|---|---|---|
     | East Harlem: γ at zero gain | 0.06 | 0.07 | 0.10 | 0.15 | 0.20 | 0.25 | none up to 0.5 |
     | Hunts Point: γ at zero gain | 0.05 | 0.06 | 0.11 | 0.17 | 0.24 | 0.34 | none up to 0.5 |

     At the strongest loyalty tested, shared data still helps the average shopper ($12–$14) at γ = 0.5.
   - *The paper's strong-income-effect example.* At ξ sd 0.9 and γ = 0.5, shared data costs the average shopper about $73 (East Harlem) and $36 (Hunts Point). That agrees with the paper's $70 and $32, which came from the same refit method.
5. **Store profit.**
   - With own records, stores lose relative to a ban in most of the fitted range (up to $48 a year per household). They gain only slightly (about $1 at most) at weak loyalty.
   - With shared data, stores lose at strong loyalty and gain at weak loyalty, and gain broadly once γ is large (up to $116).
6. **Without a carve-out, who opts out decides whether opting out costs anything.** With personal prices allowed in both directions (own records, 10% opting out):
   - Random opt-outs come out about even: the median is −$2 / +$2, and they lose in 18 and 13 of the 32 versions. That sign is unresolved.
   - When lower-income households or light shoppers opt out more, the opt-outs *gain* about $27–$47 (in all 32 versions, except 3 of 32 for lower-income opt-outs in Hunts Point). Stores lower the posted price for a pool of price-sensitive shoppers.
   - When higher-income households or store regulars opt out more, the opt-outs *lose* about $39–$107, in all 32 versions. The posted price rises.
7. **Under the discounts-only rule, how much opt-outs pay depends on who they are and how many there are.** The ordering of patterns is the same in every version, in both neighborhoods:

   | Who opts out (10%) | Median loss, 32 versions (EH / HP) | Compared with random, matched | Posted price rise (EH / HP) |
   |---|---|---|---|
   | Random | $125 / $116 | — | 3.1% / 3.6% |
   | Lower-income tilt | $102 / $97 | less, in 32/32 (EH) and 25/32 (HP) | 2.7% / 2.9% |
   | Higher-income tilt | $157 / $146 | more, 32/32 | 4.1% / 4.1% |
   | Lighter shoppers | $81 / $76 | less, 32/32 | 3.4% / 4.2% |
   | Store regulars | $189 / $147 | more, 32/32 | 3.7% / 4.3% |

   - The spread across versions is wide: the 10th–90th percentile of the opt-outs' loss runs from about $22 to $674.
   - When lower-income households opt out more, the poorest fifth as a whole gains $20 (EH) and $16 (HP) less than under random opt-out. Its average gain falls to about $9 and $2.
   - **How many opt out** (best fit, discounts-only):
     - Each opt-out pays less as more opt out: in East Harlem with random opt-out, $207 at 5%, $159 at 10%, $112 at 20% and $60 at 40%.
     - The total paid by opt-outs, spread over all households, rises: $10, $16, $22 and $24.
     - When 40% opt out and they lean higher-income, the average household loses ($6 EH / $4 HP) and stores gain ($8 / $6).
   - **Median floor** (best fit): opt-outs still lose in every pattern, but less: $89 / $76 for random, against $159 / $139 without the floor.

### Unresolved

- 151 of the 504 grid cells have an unresolved sign: the mean is within 2 standard errors of zero, the seeds disagree in sign, or (for shared data) it is within the $5 draw-error threshold.
  - The $5 threshold is conservative. It is the largest change measured at γ = 0.5; at the fitted income effect the measured change was under $1.
  - Most unresolved cells are at weak loyalty (ξ sd ≤ 0.6), where every effect is a few dollars.
- **Inside the fitted range, shared data's average gain over a ban touches zero.** At ξ sd 0.3 and γ 0.06–0.072 the means are −$0.3 to +$0.2, all unresolved. The two zero crossings found inside the fitted range (γ ≈ 0.06–0.07) are both unresolved. The model cannot say whether shared data helps or hurts the average shopper there; it can say the amount is under a few dollars.
- Of the 18 zero-gain boundaries found, only one has resolved cells on both sides: shared data in East Harlem at ξ sd 2.0, γ ≈ 0.25. The rest are approximate.
- Ten of the 738 opt-out runs did not converge in the iteration limit:
  - six best-fit floor runs: in East Harlem, lower-income (ρ 0.5), higher-income (ρ 0.5 and 0.9) and regulars (ρ 0.5 and 0.9); in Hunts Point, regulars (ρ 0.9);
  - four discounts-only runs with lighter shoppers opting out (versions 16, 19, 23).

  They are kept and flagged in `optout_runs.csv` (`conv`). None of them changes a sign in the tables above.
- **The calibration targets lean against strong income effects.**
  - Every grid point with γ ≥ 0.1 fits the five targets worse than any of the 32 accepted versions, and so does ξ sd 2.8 at γ = 0.072.
  - The cause is almost entirely the income-gap target: how much more often higher- than lower-income households shop at full-service stores. That target is 0.054. At ξ sd 0.9 the model gives 0.02 at γ = 0, 0.16 at γ = 0.072 and 0.83 at γ = 0.5.
  - So the scenarios where shared data clearly hurts shoppers are not just unmeasured; within this model they conflict with the one target that bears on income. A model in which income also shifts tastes could reconcile them, and this study does not test that.

### Seed noise against sensitivity to assumptions

- **Seeds.** Across the three seeds the standard error of a cell's mean is at most $11 for shoppers and $9 for stores; most cells are far tighter.
- **Assumptions.** Moving loyalty across its fitted range changes the own-records gain by about $50. Moving γ from 0.072 to 0.5 changes the shared-data gain by up to $88 (East Harlem) and $47 (Hunts Point).
- **Opt-outs.** For the best fit's random discounts-only case, the three seeds give $159, $171 and $147 (East Harlem). Across the 32 versions the same quantity ranges from about $50 to $330 (10th–90th percentile).
- Assumptions dominate everywhere except at weak loyalty, where the effects themselves are within noise.

### A wording issue in the paper's 10% setting

- The paper's "10% anonymous" draws each household's anonymity against a 0.1 threshold. In the seed used, that leaves 83 of 1,000 households, or 8.3%, anonymous.
- This study takes exactly 10%. Because each opt-out pays less when more opt out, the paper's random discounts-only medians ($131 / $125) are $5–$10 above this study's ($125 / $116).
- Either label the paper's setting "about 8%" or rerun it at exactly 10%. The direction is unaffected.

## Figures

![Loyalty × income-effect map, East Harlem](fig_grid_east_harlem.png)

East Harlem. Each cell is the mean of 3 seeds. Hatched, non-bold cells have an unresolved sign. Thick lines separate cells of opposite sign. The dashed box is the fitted range. Rows are not evenly spaced. `fig_grid_hunts_point.png` shows the same for Hunts Point.

![Who opts out, discounts-only](fig_optout_discount.png)

Discounts-only rule, own records, 10% opting out. Points are the 32 fitted versions; bars are medians. `fig_optout_allow.png` shows the same with personal prices allowed in both directions.

![How many opt out](fig_optout_rates.png)

Best-fitting version, discounts-only, own records.

## Follow-ups (scoped, not built)

See `FOLLOWUPS.md`.

- **A substitutable category** (for example, a store brand beside a national brand) would test whether trading down inside a store blunts the discounts-only rule's shelf-price rise, and whether it changes the progressive pattern. It needs a within-category substitution elasticity, ideally by income. Licensed scanner panels are the usual source.
- **Store-switching benchmark.** Two independent studies were read in full: Popkowski Leszczyc & Timmermans (1997) and Rhee & Bell (2002).
  - Neither is comparable enough to validate the model's loyalty parameter, and no validation is claimed.
  - The model's best fit implies about a 25% trip-to-trip repeat rate. The first study's 43% is reached only near the top of the fitted loyalty range.
  - If the benchmarks bear on the model at all, they lean against the weak-loyalty end of the fitted range.

## Suggested wording changes

The exact edits are in `WORDING.md`.

## Files

`model/study.py`, `model/study_figs.py` (code). Outputs in `study/`:

- `reproduce.json`: the reproduction check.
- `grid_runs.csv`: every grid run.
- `grid_summary.csv`: per cell: mean, SE, per-seed values, unresolved reason, income groups, stores.
- `grid_boundaries.csv`: zero crossings.
- `optout_runs.csv`: every opt-out run.
- `optout_summary.csv`: 32-version medians and matched differences.
- `repeat_shopping.csv`: the model's implied repeat-shopping statistics.
- `FOLLOWUPS.md`, `WORDING.md`, and the PNG figures.
