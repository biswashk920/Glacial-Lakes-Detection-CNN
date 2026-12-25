"""Run the trained model over Nepal basins (any epoch), vectorise lakes and attach attributes.

Output per epoch: outputs/lakes_<epoch>.geojson (EPSG:4326) with
  lake_id, basin, area_km2, perimeter_m, elev_m, lon, lat, mean_prob, glacier_dist_m, lake_type

    python -m src.predict --epoch recent
    python -m src.predict --epoch past
"""
import argparse

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio import features as rfeat
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from shapely.geometry import shape

from . import config as C
from .features import make_features, valid_mask
from .train import build_model, predict_array

MIN_AREA_KM2 = 0.003   # ICIMOD inventory minimum mapping unit (30 px at 10 m)
MIN_ELEV_M = 3000      # glacial-lake zone; drops valley rivers / ponds
# Deep-gorge terrain shadow (seen in the Annapurna/Manang basin) can look like water. Real lakes are flat in
# the Copernicus DEM (water surfaces are flattened) and have clearly positive NDWI; shadow strips are neither.
# Checked on all lakes of 3 basins: removes ~5 %, none of ICIMOD's dangerous lakes (scripts/diagnostics/lake_feature_stats.py).
SHADOW_NDWI_MAX = 0.12
SHADOW_SLOPE_MIN = 5.0


def basin_mosaic(epoch, basin):
    tifs = sorted((C.IMAGERY / epoch / basin).glob("*.tif"))
    srcs = [rasterio.open(t) for t in tifs]
    arr, tr = merge(srcs)
    crs = srcs[0].crs
    for s in srcs:
        s.close()
    return arr, tr, crs


def glacier_distance(basin, tr, crs, shape_):
    """Distance (m) from each 10 m pixel to the nearest GLIMS glacier pixel."""
    with rasterio.open(C.DATA / "ancillary" / basin / "glacier.tif") as s:
        g = np.zeros(shape_, np.uint8)
        reproject(s.read(1), g, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.nearest)
    return ndimage.distance_transform_edt(g == 0) * C.SCALE


def lake_type(d):
    if d <= 50:
        return "glacier-contact (supraglacial/proglacial)"
    if d <= 2000:
        return "proglacial (detached, <2 km)"
    return "glacier-fed / other (>2 km)"


def run(epoch, model, device, thr=0.5, save_prob=True):
    out_rows, n_shadow = [], {}
    for basin in C.NEPAL_BASINS:
        raw, tr, crs = basin_mosaic(epoch, basin)
        prob = predict_array(model, make_features(raw), device)
        prob[~valid_mask(raw)] = 0
        if save_prob:
            pdir = C.DATA / "pred" / epoch
            pdir.mkdir(parents=True, exist_ok=True)
            with rasterio.open(pdir / f"{basin}_prob.tif", "w", driver="GTiff", height=prob.shape[0],
                               width=prob.shape[1], count=1, dtype="uint8", crs=crs, transform=tr,
                               compress="deflate") as d:
                d.write((prob * 255).astype(np.uint8), 1)
        binm = ndimage.binary_opening(prob > thr, iterations=1)
        elev = raw[6].astype(np.float32)
        f = raw.astype(np.float32)
        ndwi = (f[1] - f[3]) / (f[1] + f[3] + 1)
        slope = f[7] / 100.0
        gdist = glacier_distance(basin, tr, crs, binm.shape)
        lab, n = ndimage.label(binm)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        px = ndimage.sum(np.ones_like(lab), lab, idx)
        e_med = ndimage.median(elev, lab, idx)
        p_mean = ndimage.mean(prob, lab, idx)
        g_min = ndimage.minimum(gdist, lab, idx)
        n_mean = ndimage.mean(ndwi, lab, idx)
        s_med = ndimage.median(slope, lab, idx)
        big = (px * C.SCALE**2 / 1e6 >= MIN_AREA_KM2) & (e_med >= MIN_ELEV_M)
        shadow = big & (n_mean < SHADOW_NDWI_MAX) & (s_med > SHADOW_SLOPE_MIN)
        n_shadow[basin] = int(shadow.sum())
        keep = {int(i): (e, p, g, nm, sm) for i, e, p, g, nm, sm, ok in
                zip(idx, e_med, p_mean, g_min, n_mean, s_med, big & ~shadow) if ok}
        geoms, rows = [], []
        for geom, val in rfeat.shapes(lab.astype(np.int32), mask=np.isin(lab, list(keep)), transform=tr):
            e, p, g, nm, sm = keep[int(val)]
            geoms.append(shape(geom))
            rows.append({"comp": int(val), "basin": basin, "elev_m": float(e), "mean_prob": float(p),
                         "glacier_dist_m": float(g), "ndwi": float(nm), "slope_med": float(sm)})
        if not geoms:
            continue
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
        gdf = gdf.dissolve(by="comp", as_index=False).drop(columns="comp")  # multi-part lakes -> one feature
        gdf["area_km2"] = gdf.area / 1e6
        gdf["perimeter_m"] = gdf.length
        cen = gdf.representative_point().to_crs(4326)
        gdf["lon"], gdf["lat"] = cen.x.round(5), cen.y.round(5)
        out_rows.append(gdf.to_crs(4326))
        print(f"[{epoch}] {basin:13s} {len(gdf):4d} lakes, {gdf.area_km2.sum():7.2f} km2 "
              f"({n_shadow[basin]} shadow objects removed)", flush=True)

    import pandas as pd
    lakes = gpd.GeoDataFrame(pd.concat(out_rows, ignore_index=True), geometry="geometry", crs=4326)
    lakes["lake_type"] = lakes["glacier_dist_m"].apply(lake_type)
    lakes = dedupe(lakes)
    lakes["lake_id"] = [f"GL{lo:.3f}E{la:.3f}N".replace(".", "") for lo, la in zip(lakes.lon, lakes.lat)]
    import json
    json.dump(n_shadow, open(C.OUTPUTS / f"shadow_removed_{epoch}.json", "w"))
    for c in ["area_km2", "elev_m", "mean_prob", "glacier_dist_m", "perimeter_m", "ndwi", "slope_med"]:
        lakes[c] = lakes[c].astype(float).round(4)
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    lakes.to_file(C.OUTPUTS / f"lakes_{epoch}.geojson", driver="GeoJSON")
    print(f"[{epoch}] TOTAL {len(lakes)} lakes, {lakes.area_km2.sum():.2f} km2", flush=True)
    return lakes


def dedupe(lakes):
    """Basin boxes overlap; a lake mapped twice keeps its largest copy."""
    lakes = lakes.sort_values("area_km2", ascending=False).reset_index(drop=True)
    utm = lakes.to_crs(32645)
    sidx = utm.sindex
    drop = set()
    for i, geom in enumerate(utm.geometry):
        if i in drop:
            continue
        for j in sidx.query(geom, predicate="intersects"):
            if j > i and j not in drop:
                inter = geom.intersection(utm.geometry.iloc[j]).area
                if inter > 0.5 * utm.geometry.iloc[j].area:
                    drop.add(j)
    return lakes.drop(index=list(drop)).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", default="recent")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(C.MODELS / "unet_mnv2.pth", map_location=device, weights_only=True))
    run(a.epoch, model, device, a.thr)
