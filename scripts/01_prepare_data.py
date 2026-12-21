"""Download the Leiden Ranking and GDP data and build the six balanced panels.

Only needed to rebuild data/panels.npz and data/stability_sd.npz from the sources.
"""
import hashlib, html, re, urllib.request, zipfile
import numpy as np, pandas as pd
from common import DATA, FIELDS, V

ODS_URL = "https://zenodo.org/records/13868018/files/CWTS%20Leiden%20Ranking%20Open%20Edition%202024%20-%20Results.ods?download=1"
ODS_MD5 = "f73d88392351f36898dcfe3e598e1e60"
OWID_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
COLS = {"Collab": "PP_collab", "IntCollab": "PP_int_collab", "Industry": "PP_industry_collab", "Local": "PP_short_dist_collab",
        "Distant": "PP_long_dist_collab", "OA": "PP_OA", "Impact": "PP_top10"}
MIN_PUBS = 200


def read_ods(path):
    """Stream the 'Results' sheet; it is too large for the usual readers."""
    cell = re.compile(rb"<table:(?:covered-)?table-cell([^>]*?)(/>|>(.*?)</table:(?:covered-)?table-cell>)", re.S)
    val, rep = re.compile(rb'office:value="([^"]*)"'), re.compile(rb'number-columns-repeated="(\d+)"')
    par, tag = re.compile(rb"<text:p[^>]*>(.*?)</text:p>", re.S), re.compile(rb"<[^>]+>")

    def parse(row):
        out = []
        for m in cell.finditer(row):
            r = rep.search(m[1]); n = int(r[1]) if r else 1
            v = val.search(m[1])
            x = v[1].decode() if v else html.unescape(tag.sub(b"", b" ".join(par.findall(m[3]))).decode()) if m[3] else ""
            if n > 1000:
                break
            out += [x] * n
        return out

    z, buf, inside, header, rows = zipfile.ZipFile(path).open("content.xml"), b"", False, None, []
    while chunk := z.read(1 << 24):
        parts = (buf + chunk).split(b"</table:table-row>")
        buf = parts.pop()
        for p in parts:
            inside = inside or b'table:name="Results"' in p
            if not inside:
                continue
            r = parse(p)
            if header is None:
                header = r
            else:
                rows.append(r)
    d = pd.DataFrame(rows, columns=header)
    return d[d.University.fillna("") != ""]


ods, owid = DATA / "leiden2024.ods", DATA / "owid-co2-data.csv"
if not ods.exists():
    print("downloading the Leiden Ranking results (265 MB) ...", flush=True)
    urllib.request.urlretrieve(ODS_URL, ods)
if hashlib.md5(ods.read_bytes()).hexdigest() != ODS_MD5:
    raise SystemExit("MD5 of the Leiden file does not match the one published on Zenodo")
if not owid.exists():
    urllib.request.urlretrieve(OWID_URL, owid)

L = read_ods(ods)
d = L[L.Frac_counting == "1"].copy()
for c in ["collab_P", *COLS.values(), *(f"{c}_{b}" for c in COLS.values() for b in ("lb", "ub"))]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["y0"] = d.Period.str[:4].astype(int)
g = pd.read_csv(owid, usecols=["country", "year", "population", "gdp"])
g["country"] = g.country.replace({"Czechia": "Czech Republic", "Vietnam": "Viet Nam"})
pc = {(c, y): v for c, y, v in zip(g.country, g.year, g.gdp / g.population)}
# mean GDP per capita over the years of the window for which it is available
gdp = {}
for c, y in set(zip(d.Country, d.y0)):
    v = [x for x in (pc.get((c, y + k), np.nan) for k in range(4)) if x == x]
    gdp[c, y] = np.mean(v) if v else np.nan
d["GDP"] = [gdp[k] for k in zip(d.Country, d.y0)]
d["Size"] = d.collab_P
for a, b in COLS.items():
    d[a], d["sd_" + a] = d[b], (d[b + "_ub"] - d[b + "_lb"]) / 3.92

panels, sds = {}, {}
for name, f in FIELDS.items():
    q = d[(d.Field == name) & d.GDP.notna()]
    k = q.groupby("ROR ID").Size.agg(["min", "count"])
    ids = k.index[(k["min"] >= MIN_PUBS) & (k["count"] == 14)]
    q = q[q["ROR ID"].isin(ids)].sort_values(["ROR ID", "y0"])
    panels[f] = q[V].to_numpy(float).reshape(len(ids), 14, len(V))
    panels[f + "_c"] = q.Country.to_numpy()[::14].astype(str)
    s = np.zeros_like(panels[f])
    for j, v in enumerate(V):
        if v in COLS:
            s[:, :, j] = q["sd_" + v].to_numpy(float).reshape(len(ids), 14)
    sds[f] = s
    print(f, len(ids), "universities")
np.savez_compressed(DATA / "panels.npz", **panels)
np.savez_compressed(DATA / "stability_sd.npz", **sds)
