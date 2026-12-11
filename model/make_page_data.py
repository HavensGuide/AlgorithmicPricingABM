"""Combine model v2 results, robustness checks, bots and calibration into page/data.json."""
import json
import numpy as np
d2 = json.load(open("data2.json")); rb = json.load(open("robust2.json")); bt = json.load(open("bots.json"))
po = json.load(open("posterior.json")); acc = po["accepted"]
pct = lambda v: [round(float(np.percentile(v, q)), 3) for q in (10, 50, 90)]
calib = dict(target=po["target"], tol=po["tol"], n=len(acc),
             moments={k: pct([r["moments"][k] for r in acc]) for k in po["target"]},
             params={k: pct([r["params"][k] for r in acc]) for k in acc[0]["params"]})
wi = json.load(open("whatif.json")); shapes = json.load(open("../data/shapes.json"))
json.dump(dict(model=d2, robust=rb, bots=bt, calib=calib, whatif=wi, shapes=shapes, gamma_fit=acc[0]["params"]["gamma"]), open("../page/data.json", "w"), separators=(",", ":"))
print("wrote page/data.json")
