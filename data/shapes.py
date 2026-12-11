"""Tract outlines for the page's maps: Census cartographic boundary tracts (2023,
1:500k, clipped to the shoreline, so rivers and bays show as gaps), projected to km
around each market area and lightly simplified. Writes shapes.json:
{site: {"box": [x0, y0, x1, y1], "tracts": [{"i": index in sites.json or -1, "rings": [[[x, y], ...]]}]}}"""
import json, math, zipfile, io
import shapefile

PAD_KM, MIN_STEP_KM = 0.6, 0.02
sites = json.load(open("sites.json"))["sites"]
z = zipfile.ZipFile("raw/cb_2023_36_tract_500k.zip")
nm = [n for n in z.namelist() if n.endswith(".shp")][0][:-4]
sf = shapefile.Reader(shp=io.BytesIO(z.read(nm + ".shp")), dbf=io.BytesIO(z.read(nm + ".dbf")), shx=io.BytesIO(z.read(nm + ".shx")))
fields = [f[0] for f in sf.fields[1:]]
gi = fields.index("GEOID")
recs = [(r[gi], s) for r, s in zip(sf.records(), sf.shapes()) if r[gi][2:5] in ("005", "047", "061", "081")]


def simplify(ring):
    out = [ring[0]]
    for p in ring[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= MIN_STEP_KM:
            out.append(p)
    return out if len(out) >= 4 else None


res = {}
for key, s in sites.items():
    lat0, lon0 = s["lat"], s["lon"]
    kx, ky = 111.32 * math.cos(math.radians(lat0)), 110.57
    pts = [((t["lon"] - lon0) * kx, (t["lat"] - lat0) * ky) for t in s["tracts"]] + \
          [((t["lon"] - lon0) * kx, (t["lat"] - lat0) * ky) for t in s["stores"]]
    x0 = min(p[0] for p in pts) - PAD_KM; x1 = max(p[0] for p in pts) + PAD_KM
    y0 = min(p[1] for p in pts) - PAD_KM; y1 = max(p[1] for p in pts) + PAD_KM
    idx = {t["geoid"]: i for i, t in enumerate(s["tracts"])}
    out = []
    for g, shp in recs:
        bx0, by0, bx1, by1 = shp.bbox
        if (bx1 - lon0) * kx < x0 or (bx0 - lon0) * kx > x1 or (by1 - lat0) * ky < y0 or (by0 - lat0) * ky > y1:
            continue
        parts = list(shp.parts) + [len(shp.points)]
        rings = []
        for a, b in zip(parts[:-1], parts[1:]):
            r = simplify([(round((lo - lon0) * kx, 3), round((la - lat0) * ky, 3)) for lo, la in shp.points[a:b]])
            if r:
                rings.append(r)
        if rings:
            out.append(dict(i=idx.get(g, -1), rings=rings))
    res[key] = dict(box=[round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], tracts=out)
    print(key, "tracts drawn", len(out), "study tracts matched", sum(t["i"] >= 0 for t in out), "of", len(s["tracts"]),
          "points", sum(len(r) for t in out for r in t["rings"]))
json.dump(res, open("shapes.json", "w"), separators=(",", ":"))
