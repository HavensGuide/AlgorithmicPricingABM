"""Build sites.json: stores and census tracts for two Bronx/Manhattan market areas.

Sources (raw/):
  stores.csv          NYS Retail Food Stores (data.ny.gov 9a8c-vfzj)
  gaz_tracts_36.txt   2023 Census Gazetteer, NY tracts (internal points)
  acs_b19001.dat      ACS 2019-23 5-year B19001 household income (16 brackets), Bronx + Manhattan tracts
  acs_b08201.dat      ACS 2019-23 5-year B08201 households by vehicles available
Full-service grocery = store of at least MIN_SQFT square feet.
"""
import csv, json, re, math
MIN_SQFT = 7500
HH_RADIUS_KM, STORE_RADIUS_KM = 1.6, 2.2
SITES = {"east_harlem": ("East Harlem", 40.7975, -73.9440),   # La Marqueta
         "hunts_point": ("Hunts Point", 40.8160, -73.8870)}   # The Peninsula
# not full-service grocery: pharmacies, online-only warehouses, bakeries, distributors
EXCLUDE = r"CVS|WALGREEN|DUANE READE|RITE AID|FRESH ?DIRECT|PRIME NOW|AMAZON|BAKERY|BAKING|DISTRIBUT|WHOLESALE PRODUCE|MEAT CORP|PROVISIONS|IMPORT|DOLLAR|ORWASHER"
BRACKETS = [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40), (40, 45), (45, 50),
            (50, 60), (60, 75), (75, 100), (100, 125), (125, 150), (150, 200), (200, 300)]  # $000; last open-ended

def km(a, b, c, d):
    p = math.pi / 180
    x = (d - b) * p * math.cos((a + c) / 2 * p); y = (c - a) * p
    return 6371 * math.hypot(x, y)

def acs(path):
    rows = list(csv.reader(open(path), delimiter="|"))
    h = rows[0]
    return {r[0][-11:]: dict(zip(h, r)) for r in rows[1:]}

gaz = {}
for r in csv.DictReader(open("raw/gaz_tracts_36.txt"), delimiter="\t"):
    r = {k.strip(): v.strip() for k, v in r.items()}
    gaz[r["GEOID"]] = (float(r["INTPTLAT"]), float(r["INTPTLONG"]))
inc, car = acs("raw/acs_b19001.dat"), acs("raw/acs_b08201.dat")

stores = []
for r in csv.DictReader(open("raw/stores.csv", encoding="utf-8", errors="replace")):
    if r["County"] not in ("BRONX", "NEW YORK"):
        continue
    try:
        sq = float(r["Square Footage"] or 0)
    except ValueError:
        continue
    m = re.search(r"POINT \(([-\d.]+) ([-\d.]+)\)", r["Georeference"] or "")
    nm = (r["DBA Name"] + " " + r["Entity Name"]).upper()
    if re.search(EXCLUDE, nm) or "D" in r["Establishment Type"].replace(",", ""):
        continue
    if sq >= MIN_SQFT and m:
        stores.append(dict(name=(r["DBA Name"] or r["Entity Name"]).strip().title(), sqft=sq,
                           lon=float(m.group(1)), lat=float(m.group(2))))

out = {}
for key, (label, la, lo) in SITES.items():
    st = [s for s in stores if km(la, lo, s["lat"], s["lon"]) <= STORE_RADIUS_KM]
    tr = []
    for g, (tla, tlo) in gaz.items():
        if g in inc and g in car and km(la, lo, tla, tlo) <= HH_RADIUS_KM:
            hh = int(inc[g]["B19001_E001"] or 0)
            if hh < 50:
                continue
            br = [int(inc[g][f"B19001_E{k:03d}"] or 0) for k in range(2, 18)]
            nocar = int(car[g]["B08201_E002"] or 0) / max(int(car[g]["B08201_E001"] or 1), 1)
            tr.append(dict(geoid=g, lat=tla, lon=tlo, hh=hh, brackets=br, nocar=round(nocar, 3)))
    out[key] = dict(label=label, lat=la, lon=lo, stores=st, tracts=tr)
    hh = sum(t["hh"] for t in tr)
    print(f"{label}: {len(st)} stores >= {MIN_SQFT} sq ft within {STORE_RADIUS_KM} km, {len(tr)} tracts, {hh} households, "
          f"no-car share {sum(t['hh']*t['nocar'] for t in tr)/hh:.2f}")
json.dump(dict(meta=dict(min_sqft=MIN_SQFT, hh_radius_km=HH_RADIUS_KM, store_radius_km=STORE_RADIUS_KM,
                         brackets_k=BRACKETS), sites=out), open("sites.json", "w"), indent=0)
