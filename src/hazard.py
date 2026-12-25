"""GLOF hazard screening for the detected lakes: change 2016/17 -> 2023/24, flood path, exposure, ranking.

For each lake >= 0.02 km2 (recent epoch):
  growth        area change vs the 2016/17 map (same model, same processing)
  glacier       distance to nearest GLIMS glacier (contact = mother glacier can calve / ice-avalanche into it)
  steep_frac    share of the 1 km ring around the lake steeper than 30 deg (avalanche / rockfall triggers)
  flood path    D8 trace down the HydroSHEDS flow-direction grid for 60 km
  pop_exposed   GHSL 2020 people on the valley floor (<= 60 m above the path, within ~500 m) along it
  bldg_exposed  Google Open Buildings v3 (confidence >= 0.7) on the same valley floor
  first_settle  distance along the path to the first cell cluster with >= 25 people

Scores are deliberately simple and transparent (min-max of ranks), in the spirit of ICIMOD's
first-order PDGL screening; this is a screening tool, not a substitute for field assessment.

    python -m src.hazard
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy import ndimage

from . import config as C

D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
PATH_KM = 60
DECAY_KM = 25   # exposure weight exp(-d/25 km): a GLOF attenuates down-valley; nearby villages matter most
MIN_LAKE_KM2 = 0.02


def load_anc(basin):
    d = C.DATA / "ancillary" / basin
    r = {}
    for k in ("flowdir", "elev90", "pop", "buildings"):
        with rasterio.open(d / f"{k}.tif") as s:
            r[k] = s.read(1)
            r["tr"] = s.transform
    lat = r["tr"][5] + r["tr"][4] * np.arange(r["elev90"].shape[0])
    dy = 92.6
    dx = dy * np.cos(np.deg2rad(lat))[:, None]
    gy, gx = np.gradient(r["elev90"].astype(np.float32))
    r["slope"] = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    return r


def trace(anc, lon, lat, lake_geom_mask_fn=None):
    fd, tr = anc["flowdir"], anc["tr"]
    H, W = fd.shape
    r, c = rowcol(tr, lon, lat)
    path, dist, step_m = [], 0.0, 92.6
    seen = set()
    while 0 <= r < H and 0 <= c < W and dist < PATH_KM * 1000 and (r, c) not in seen:
        seen.add((r, c))
        path.append((r, c, dist))
        code = int(fd[r, c])
        if code not in D8:
            break
        dr, dc = D8[code]
        dist += step_m * (1.414 if dr and dc else 1.0)
        r, c = r + dr, c + dc
    return path


def exposure(anc, path):
    """People/buildings on the valley floor along the flood path (<= 60 m above it, within 5 cells ~ 460 m).
    60 m because Himalayan villages sit on river terraces (e.g. Thame, hit in 2023, is well above the channel)."""
    if len(path) < 3:
        return 0.0, 0, 0.0, None, None
    rr = np.array([p[0] for p in path]); cc = np.array([p[1] for p in path]); dd = np.array([p[2] for p in path])
    r0, r1 = max(rr.min() - 6, 0), rr.max() + 7
    c0, c1 = max(cc.min() - 6, 0), cc.max() + 7
    elev = anc["elev90"][r0:r1, c0:c1].astype(np.float32)
    pop = anc["pop"][r0:r1, c0:c1]
    bld = anc["buildings"][r0:r1, c0:c1]
    m = np.ones_like(elev, bool)
    m[rr - r0, cc - c0] = False
    dist, (ir, ic) = ndimage.distance_transform_edt(m, return_indices=True)
    path_elev = elev[ir, ic]
    floor = (dist <= 5) & (elev <= path_elev + 60)
    # distance along path for each floor cell = distance of its nearest path cell
    along = np.full(elev.shape, np.inf, np.float32)
    along[rr - r0, cc - c0] = dd
    along_near = along[ir, ic]
    exposed = pop * floor
    total = float(exposed.sum())
    n_bld = int((bld * floor).sum())
    w = np.exp(-np.where(np.isfinite(along_near), along_near, 1e9) / 1000.0 / DECAY_KM)
    weighted = float(0.5 * np.log10(1 + (exposed * w).sum()) + 0.5 * np.log10(1 + (bld * floor * w).sum()))
    # first settlement: first km bin along the path with >= 25 people
    first = None
    km = (along_near[floor] // 1000).astype(int)
    if km.size:
        per_km = np.bincount(km, weights=exposed[floor])
        hit = np.flatnonzero(per_km >= 25)
        first = float(hit[0]) if hit.size else None
    drop = float(anc["elev90"][rr[0], cc[0]] - anc["elev90"][rr[-1], cc[-1]])
    return total, n_bld, weighted, first, drop


def ring_steepness(anc, lon, lat, radius_cells=11):
    s = anc["slope"]
    r, c = rowcol(anc["tr"], lon, lat)
    win = s[max(r - radius_cells, 0):r + radius_cells + 1, max(c - radius_cells, 0):c + radius_cells + 1]
    return float((win > 30).mean()) if win.size else 0.0


def match_growth(recent, past):
    ru, pu = recent.to_crs(32645), past.to_crs(32645)
    sidx = pu.sindex
    past_area = []
    for g in ru.geometry:
        hits = sidx.query(g, predicate="intersects")
        past_area.append(float(pu.geometry.iloc[hits].area.sum() / 1e6) if len(hits) else 0.0)
    return np.array(past_area)


def rank01(x):
    return pd.Series(x).rank(pct=True).fillna(0).values


def main():
    recent = gpd.read_file(C.OUTPUTS / "lakes_recent.geojson")
    past = gpd.read_file(C.OUTPUTS / "lakes_past.geojson")
    recent["area_2016_km2"] = match_growth(recent, past).round(4)
    recent["growth_km2"] = (recent.area_km2 - recent.area_2016_km2).round(4)
    recent["growth_pct"] = np.where(recent.area_2016_km2 > 0,
                                    100 * recent.growth_km2 / recent.area_2016_km2.clip(lower=1e-6), np.nan).round(1)
    recent["new_since_2016"] = recent.area_2016_km2 == 0

    lakes = recent[recent.area_km2 >= MIN_LAKE_KM2].copy()
    cache = {}
    out = []
    for i, row in lakes.iterrows():
        b = row.basin
        if b not in cache:
            cache[b] = load_anc(b)
        anc = cache[b]
        path = trace(anc, row.lon, row.lat)
        pop, bld, wexp, first, drop = exposure(anc, path)
        out.append({"pop_exposed": round(pop), "bldg_exposed": bld, "exposure_raw": wexp, "first_settlement_km": first, "path_drop_m": drop,
                    "steep_frac": round(ring_steepness(anc, row.lon, row.lat), 3),
                    "flood_path": [(float(anc["tr"][2] + (c + 0.5) * anc["tr"][0]),
                                    float(anc["tr"][5] + (r + 0.5) * anc["tr"][4])) for r, c, _ in path[::3]]})
    extra = pd.DataFrame(out, index=lakes.index)
    lakes = pd.concat([lakes, extra], axis=1)

    contact = np.clip(1 - lakes.glacier_dist_m / 2000, 0, 1)            # 1 at glacier, 0 beyond 2 km
    growth = rank01(lakes.growth_km2.clip(lower=0) + 0.5 * lakes.new_since_2016)
    lakes["hazard_score"] = (0.30 * rank01(lakes.area_km2) + 0.25 * growth + 0.25 * contact
                             + 0.20 * rank01(lakes.steep_frac)).round(3)
    lakes["exposure_score"] = (lakes.exposure_raw / lakes.exposure_raw.max()).round(3)
    lakes["hazard_rank"] = lakes.hazard_score.rank(ascending=False, method="first").astype(int)
    lakes["risk_score"] = (lakes.hazard_score * (0.4 + 0.6 * lakes.exposure_score)).round(3)
    lakes = lakes.sort_values("risk_score", ascending=False)
    lakes["risk_rank"] = np.arange(1, len(lakes) + 1)
    lakes["priority"] = pd.cut(lakes.risk_rank, [0, 20, 60, 10**9], labels=["High", "Medium", "Low"]).astype(str)

    paths = gpd.GeoDataFrame(
        lakes[["lake_id", "risk_rank"]].copy(),
        geometry=gpd.GeoSeries.from_wkt(
            ["LINESTRING (" + ", ".join(f"{x:.5f} {y:.5f}" for x, y in p) + ")" if len(p) > 1 else "LINESTRING EMPTY"
             for p in lakes.flood_path]), crs=4326)
    lakes = lakes.drop(columns=["flood_path", "exposure_raw"])
    lakes.to_file(C.OUTPUTS / "lakes_hazard.geojson", driver="GeoJSON")
    paths[~paths.is_empty].to_file(C.OUTPUTS / "flood_paths.geojson", driver="GeoJSON")
    recent.to_file(C.OUTPUTS / "lakes_recent_with_change.geojson", driver="GeoJSON")

    summ = {
        "n_lakes_recent": int(len(recent)), "area_recent_km2": round(float(recent.area_km2.sum()), 2),
        "n_lakes_past": int(len(past)), "area_past_km2": round(float(past.area_km2.sum()), 2),
        "n_new_since_2016": int(recent.new_since_2016.sum()),
        "n_screened": int(len(lakes)),
        "pop_exposed_top20": int(lakes.head(20).pop_exposed.sum()),
        "bldg_exposed_top20": int(lakes.head(20).bldg_exposed.sum()),
        "by_basin_past": past.groupby("basin").agg(n=("area_km2", "size"), area_km2=("area_km2", "sum")).round(2).to_dict("index"),
        "by_basin": recent.groupby("basin").agg(n=("area_km2", "size"), area_km2=("area_km2", "sum")).round(2).to_dict("index"),
    }
    json.dump(summ, open(C.OUTPUTS / "summary.json", "w"), indent=1)
    cols = ["risk_rank", "lake_id", "basin", "area_km2", "area_2016_km2", "growth_pct", "glacier_dist_m",
            "steep_frac", "pop_exposed", "bldg_exposed", "first_settlement_km", "hazard_score", "risk_score"]
    print(lakes[cols].head(25).to_string(index=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
