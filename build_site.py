"""Assemble site/ for static hosting (Vercel, Netlify, any web server):
  site/index.html        the essay (written by hand)
  site/simulation.html   the interactive simulation (copied from personalized-pricing-simulation.html)
  site/img/*.svg         figures (site_figs.py)
The simulation gets a link back to the essay, so the folder works anywhere."""
BAR = ('<nav class="toplinks" style="font:600 14px Inter,Arial,sans-serif;padding:10px max(18px,3vw);'
       'border-bottom:1px solid #dfe2e6"><a href="./" style="color:inherit">&larr; The essay</a>'
       '<a href="https://github.com/HavensGuide/AlgorithmicPricingABM" style="color:inherit;margin-left:18px">Code and data</a></nav>')
sim = open('personalized-pricing-simulation.html', encoding='utf-8').read()
assert sim.count('<body>') == 1
sim = sim.replace('<body>', '<body>\n' + BAR, 1)
open('site/simulation.html', 'w', encoding='utf-8').write(sim)
print('site/ ready')
