# Suggested wording changes

These are proposals, not applied. Each quotes the current text and gives a replacement. Dollar figures stay illustrative: they come from one model family, and none is a forecast for either neighborhood. Sources for every new number are in `REPORT.md` and the CSVs it names.

## Essay: `site/index.html`

**1. Own-records gains (line 106).** Add a sentence after the last one.

> Current: "Shoppers come out ahead in 28 of the 32 versions."

> Suggested: "Shoppers come out ahead in 28 of the 32 versions. Treat the dollar amounts as illustrative. When I varied how attached people are to particular stores across its plausible range, the gain stayed positive but ran anywhere from about $2 to $55 a year."

**2. The progressive pattern (line 116).** Add after "...it deserves to be said plainly."

> Suggested addition: "It is also the most stable result I found. In every combination of store loyalty and income effect I tried, the poorest fifth gained more than the richest. Even where personalization left the typical household worse off, the poorest fifth still came out ahead; the loss fell on better-off households, and stores collected it."

**3. Platform vs own records (line 129).** Add after "...in the typical version it delivers about two-thirds as much."

> Suggested addition: "The ranking also survived every combination of store loyalty and income effect I tested, 84 in each neighborhood, though where loyalty is weak the difference is a dollar or two, too small to separate from the model's numerical noise."

**4. Strong income effect (lines 134–135).** Replace the paragraph that begins "Hold those numbers loosely."

> Current: "Hold those numbers loosely. They come from one refitted version, not 32. [...] The direction is the finding: with a strong income effect, shared data turns a small gain into a loss. Nobody has measured this setting for grocery shoppers, and it is the one that decides the sign."

> Suggested: "Hold those numbers loosely. They come from one refitted version, not 32, and they moved the most when I checked the model's arithmetic. Whether shared data turns a gain into a loss depends on two settings together. Where people are only loosely attached to their stores, the gain disappears at a fairly mild income effect. Where they are strongly attached, it takes a much stronger one, and at the strongest attachment I tried, shared data still helped the typical shopper. Inside the range the model was fitted to, the crossover is too close to zero to call either way. One more caution cuts against the alarming case: the income effects strong enough to produce clear losses fit the national statistics worse than any of the 32 fitted versions, because they imply a bigger gap between rich and poor households' grocery shopping than the data show. Nobody has measured either setting for grocery shoppers in these neighborhoods."

**5. The discount loophole (line 139).** Correct the share, and add who opts out.

> Current: "With 10 percent of shoppers anonymous, they pay about $131 a year more in East Harlem and $125 in Hunts Point when stores price from their own records, and $167 and $151 when stores know everything. That happens in every one of the 32 versions."

> Suggested: "With about one shopper in twelve anonymous, they pay about $131 a year more in East Harlem and $125 in Hunts Point when stores price from their own records, and $167 and $151 when stores know everything. That happens in every one of the 32 versions. It also happens whoever opts out. I tested opt-outs tilted toward lower-income households, better-off households, light shoppers and store regulars. The people who opt out lost in every version every time; what changed was how much, from about $80 a year when light shoppers opt out to about $150–$190 when regulars do. The fewer people who opt out, the more each one pays."

(The "10 percent" setting draws anonymity household by household. In the published runs it left about 8% of households anonymous. If the paper is rerun at exactly 10%, keep "10 percent" and update the figures instead.)

**6. Limitations (line 179).**

> Current: "Anonymous shoppers are drawn at random."

> Suggested: "In the headline results anonymous shoppers are drawn at random. When I tilted who opts out toward particular groups, a discounts-only rule still charged them in every case. With no carve-out, though, it mattered a great deal: lower-income or light shoppers who opt out came out ahead, while store regulars and better-off households who opt out lost."

**7. Closing (line 180).**

> Current: "The magnitudes are soft. The pattern is sturdy: stores working from their own records compete, shared data makes them compete less, and a discounts-only rule charges the people who opt out."

> Suggested: "The magnitudes are soft. Two parts of the pattern held in every scenario I tried: shared data helped shoppers less than stores' own records, and a discounts-only rule charged the people who opt out, whoever they were. Whether personalization helps or hurts the typical shopper did not hold: it turns on store loyalty and the income effect together, and near the fitted values it is too close to call."

**8. Measure the setting (line 175).**

> Current: "Measure the setting that decides the sign."

> Suggested: "Measure the two settings that decide the sign: how price sensitivity varies with income, and how attached shoppers are to their stores."

Add after the existing sentence about rotating discounts: "Repeat-visit rates from loyalty-card records, broken out by income band, would pin down the second."

## Policy brief: `paper/main.tex`

**9. Key finding (line 78).** "Roughly halves" overstates it: the median ratio across the 32 versions is about two-thirds.

> Current: "Platform data that tells every store the same thing roughly halves what shoppers gain, in every fitted version, and is the data that turns personalization against shoppers if the income effect is strong."

> Suggested: "Platform data that tells every store the same thing gives shoppers about two-thirds of what stores' own records do, less in every fitted version and at every combination of store loyalty and income effect tested, and is the data that turns personalization against shoppers if the income effect is strong."

**10. Recommendation (line 466).**

> Current: "in the simulation it roughly halves shoppers' gains"

> Suggested: "in the simulation it cuts shoppers' gains by about a third"

**11. Carve-out finding (lines 79 and 452).** Add one sentence to each.

> Suggested addition: "The penalty falls on opt-outs whoever they are, in every opt-out pattern tested, but its size depends on who opts out and how many do."

**12. Section 4, after the flip paragraph (line 190).** Add a paragraph and a figure (`study/fig_grid_*.png`).

> Suggested: "Figure X varies store loyalty and the income effect together, refitting at each point, with three random seeds. Shared data helps shoppers less than stores' own records at every point. Whether it helps them at all depends on both parameters: the zero-gain line runs from $\gamma \approx 0.05$–$0.07$ at weak loyalty to $\gamma \approx 0.25$–$0.34$ at $\sigma_\xi = 2$, and at the strongest loyalty tested ($\sigma_\xi = 2.8$) shared data still helps at $\gamma = 0.5$. Inside the fitted range the crossing is within simulation noise. Every point with $\gamma \ge 0.1$ fits the calibration targets worse than any accepted version, mainly through the income gap in supermarket use, so the strong-income-effect losses should be read as stress scenarios within this model."

**13. Section 5.2 (line 203).** Replace "The model sets aside a share of households, 10\% by default, as anonymous" with:

> Suggested: "The model sets aside a share of households as anonymous: each is anonymous with probability 10\% by default (8.3\% of households in the published runs)"

Then add after "...ends up taxing the people who opt out of being tracked.":

> Suggested: "This does not depend on anonymous households being a random draw. With exactly 10\% opting out, tilted toward lower-income households, higher-income households, light shoppers or store regulars, opt-outs lose in all 32 fitted versions under every pattern. The median loss runs from \$76 to \$189 a year, with the regulars and higher-income patterns highest and the light-shopper pattern lowest. When lower-income households opt out more, the poorest fifth's average gain falls by \$16 to \$20."

**14. Robustness section (after line 400).** Add a short subsection, "Who opts out", with `fig_optout_discount.png`:

> Suggested: "Without a carve-out, who opts out decides whether opting out costs anything. Random opt-outs come out about even. Lower-income opt-outs and light shoppers gain \$27–\$47, because stores lower the posted price for a price-sensitive pool. Regulars and higher-income households lose \$39–\$107. Under the discounts-only rule all of these lose. The more households opt out, the less each pays but the more they pay together (best fit, East Harlem: \$207 each at 5\%, \$60 at 40\%; \$10 and \$24 per household across the population)."

**15. Limitations (line 457).**

> Current: "Anonymous shoppers are drawn at random; if in practice they are disproportionately older or lower-income, the carve-out's harm would fall on them."

> Suggested: "Anonymous shoppers are drawn at random in the headline results. A stress test that tilts opting out by income, shopping frequency or store loyalty (Section X) leaves the carve-out's harm in place for every pattern, but who bears it, and how much, changes. Age is not in the model."

**16. Objections table (line 486).**

> Current: "Directions are robust; magnitudes are uncertain, and the key unknown is named and measurable."

> Suggested: "Two directions are robust within the model family: shared data helps shoppers less than own records, and a discounts-only rule charges opt-outs. Whether personalization helps the average shopper is not; it depends on two named, measurable unknowns."
