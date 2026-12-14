"""Per-version key results for the website figures. Reads res2_*.json (run2.py output, not tracked)
and writes versions.json (tracked): for each neighborhood and each of the 32 fitted parameter sets,
$ per household per year vs a ban, 10% of shoppers anonymous.
Usage: python versions.py (after run2.py)"""
import glob, json

KEYS = {"own": ("allow|own|0.1", "dcs"), "platform": ("allow|platform|0.1", "dcs"),
        "own_stores": ("allow|own|0.1", "dprofit"), "platform_stores": ("allow|platform|0.1", "dprofit"),
        "discounts_anon": ("discount|own|0.1", "anon"), "floor_anon": ("floor|own|0.1", "anon"),
        "discounts_full_anon": ("discount|full|0.1", "anon"), "floor_full_anon": ("floor|full|0.1", "anon")}

if __name__ == "__main__":
    out = {}
    for site in ("east_harlem", "hunts_point"):
        res = {}
        for f in glob.glob(f"res2_{site}_*.json"):
            for i, d in json.load(open(f)).items():
                res.setdefault(int(i), {}).update(d)
        out[site] = {name: [round(float(res[i][f"{site}|{scen}"][field]), 2) for i in sorted(res)]
                     for name, (scen, field) in KEYS.items()}
        n = len(res)
        below = sum(p < o for p, o in zip(out[site]["platform"], out[site]["own"]))
        print(site, f"{n} versions; platform below own histories in {below}")
    json.dump(out, open("versions.json", "w"), indent=0)
