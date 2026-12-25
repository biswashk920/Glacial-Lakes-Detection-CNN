"""Independent validation of the Nepal predictions (the model never saw any Nepal label).

A. ICIMOD (2020) Potentially Dangerous Glacial Lakes (PDGL, 47 lakes, mapped on 2015 Landsat):
   - detection rate of PDGL lakes inside the study basins, by hazard rank I/II/III
   - per-lake area agreement and polygon IoU, using the 2016/17 epoch (closest in time to 2015)
     and the 2023/24 epoch
   - does our hazard ranking put ICIMOD's dangerous lakes near the top?
B. ICIMOD (2020) full glacial-lake inventory, if present in data/icimod/inventory/*.shp:
   object-level precision / recall / F1 for lakes >= 0.02 km2 using the 2016/17 epoch.
C. Well-known lakes (config.KNOWN_LAKES): detected? area?

    python -m src.validate
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, box

from . import config as C

UTM = 32645


def in_study_area(gdf):
    boxes = gpd.GeoSeries([box(*v[:4]) for v in C.NEPAL_BASINS.values()], crs=4326).union_all()
    return gdf[gdf.geometry.representative_point().within(boxes)]


def match(ref, pred):
    """For each reference polygon: best-overlapping predicted polygon, area, IoU."""
    ru, pu = ref.to_crs(UTM), pred.to_crs(UTM)
    sidx = pu.sindex
    out = []
    for g in ru.geometry:
        hits = sidx.query(g.buffer(30), predicate="intersects")
        if len(hits) == 0:
            out.append((False, 0.0, 0.0)); continue
        u = pu.geometry.iloc[hits].union_all()
        inter = g.intersection(u).area
        # area of predicted lake(s) that overlap this reference lake
        out.append((True, u.area / 1e6, inter / g.union(u).area))
    return pd.DataFrame(out, columns=["detected", "pred_area_km2", "iou"], index=ref.index)


def object_prf(ref, pred, min_km2=0.02):
    ref = ref[ref.to_crs(UTM).area / 1e6 >= min_km2]
    pred = pred[pred.area_km2 >= min_km2]
    ru, pu = ref.to_crs(UTM), pred.to_crs(UTM)
    tp_ref = int(sum(len(pu.sindex.query(g, predicate="intersects")) > 0 for g in ru.geometry))
    tp_pred = int(sum(len(ru.sindex.query(g, predicate="intersects")) > 0 for g in pu.geometry))
    rec, prec = tp_ref / max(len(ru), 1), tp_pred / max(len(pu), 1)
    return {"n_ref": len(ru), "n_pred": len(pu), "recall": round(rec, 3), "precision": round(prec, 3),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3)}


def main():
    res = {}
    rec = gpd.read_file(C.OUTPUTS / "lakes_recent.geojson")
    past = gpd.read_file(C.OUTPUTS / "lakes_past.geojson")
    haz_path = C.OUTPUTS / "lakes_hazard.geojson"
    haz = gpd.read_file(haz_path) if haz_path.exists() else None

    # ---------- A. PDGL ----------
    pd_ = gpd.read_file(C.ICIMOD_DIR / "pdgl" / "PDGLs.shp").to_crs(4326)
    pd_["geometry"] = pd_.geometry.buffer(0)
    pd_in = in_study_area(pd_).copy()
    pd_in["icimod_area_km2"] = pd_in.to_crs(UTM).area / 1e6
    mp, mr = match(pd_in, past), match(pd_in, rec)
    pd_in["det_2016"], pd_in["area_2016"], pd_in["iou_2016"] = mp.detected, mp.pred_area_km2, mp.iou
    pd_in["det_2024"], pd_in["area_2024"], pd_in["iou_2024"] = mr.detected, mr.pred_area_km2, mr.iou
    if haz is not None:
        hu = haz.to_crs(UTM)
        ranks, hranks = [], []
        for g in pd_in.to_crs(UTM).geometry:
            hits = hu.sindex.query(g, predicate="intersects")
            ranks.append(int(haz.risk_rank.iloc[hits].min()) if len(hits) else None)
            hranks.append(int(haz.hazard_rank.iloc[hits].min()) if len(hits) else None)
        pd_in["our_risk_rank"] = ranks
        pd_in["our_hazard_rank"] = hranks
    a, b = pd_in.icimod_area_km2.values, pd_in.area_2016.values
    det = pd_in.det_2016.values
    res["pdgl"] = {
        "n_in_study_area": int(len(pd_in)),
        "detected_2016": int(pd_in.det_2016.sum()), "detected_2024": int(pd_in.det_2024.sum()),
        "detection_by_rank_2024": pd_in.groupby("Rank").det_2024.agg(["sum", "size"]).astype(int).to_dict("index"),
        "area_r2_2016": round(float(np.corrcoef(a[det], b[det])[0, 1] ** 2), 3) if det.sum() > 2 else None,
        "median_abs_area_err_pct_2016": round(float(np.median(np.abs(b[det] - a[det]) / a[det]) * 100), 1) if det.sum() else None,
        "median_iou_2016": round(float(pd_in.iou_2016[det].median()), 3) if det.sum() else None,
        "median_iou_2024": round(float(pd_in.iou_2024[pd_in.det_2024].median()), 3) if pd_in.det_2024.sum() else None,
    }
    if haz is not None:
        r = pd_in.our_risk_rank.dropna()
        n = len(haz)
        res["pdgl"]["n_screened_lakes"] = int(n)
        res["pdgl"]["pdgl_in_our_top20"] = int((r <= 20).sum())
        res["pdgl"]["pdgl_in_our_top50"] = int((r <= 50).sum())
        res["pdgl"]["median_percentile_of_pdgl_in_our_ranking"] = round(float((r / n).median() * 100), 1) if len(r) else None
        h = pd_in.our_hazard_rank.dropna()
        res["pdgl"]["pdgl_in_our_hazard_top50"] = int((h <= 50).sum())
        res["pdgl"]["median_percentile_of_pdgl_in_hazard_ranking"] = round(float((h / n).median() * 100), 1) if len(h) else None
        # rank I (highest ICIMOD hazard) vs II/III: do we also score them higher?
        res["pdgl"]["median_hazard_percentile_by_icimod_rank"] = (pd_in.groupby("Rank").our_hazard_rank.median() / n * 100).round(1).to_dict()
    cols = ["GL_ID", "Sub_Basin", "Country", "Rank", "icimod_area_km2", "area_2016", "area_2024", "iou_2016",
            "iou_2024"] + (["our_risk_rank", "our_hazard_rank"] if haz is not None else [])
    tbl = pd_in[cols].sort_values("Rank").round(3)
    tbl.to_csv(C.OUTPUTS / "validation_pdgl.csv", index=False)
    res["pdgl_table"] = json.loads(tbl.to_json(orient="records"))
    print(tbl.to_string(index=False))

    # ---------- B. full inventory (optional) ----------
    inv_files = list((C.ICIMOD_DIR / "inventory").glob("**/*.shp")) if (C.ICIMOD_DIR / "inventory").exists() else []
    if inv_files:
        inv = gpd.read_file(inv_files[0]).to_crs(4326)
        inv["geometry"] = inv.geometry.buffer(0)
        inv = in_study_area(inv)
        res["inventory_2016epoch"] = object_prf(inv, past)
        res["inventory_2024epoch"] = object_prf(inv, rec)
        m = match(inv[inv.to_crs(UTM).area / 1e6 >= 0.02], past)
        res["inventory_2016epoch"]["median_iou_matched"] = round(float(m.iou[m.detected].median()), 3)
    else:
        res["inventory"] = "not available (place ICIMOD inventory shapefile in data/icimod/inventory/)"

    # ---------- C. known lakes ----------
    ru = rec.to_crs(UTM)
    known = []
    for name, (lon, lat, area, src) in C.KNOWN_LAKES.items():
        pt = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(UTM).iloc[0]
        d = ru.distance(pt)
        j = d.idxmin()
        hit = d[j] < 300
        known.append({"lake": name, "reference_km2": area, "reference": src, "detected": bool(hit),
                      "pred_area_km2": round(float(rec.area_km2[j]), 3) if hit else None,
                      "risk_rank": (int(haz.risk_rank[haz.lake_id == rec.lake_id[j]].iloc[0])
                                    if hit and haz is not None and (haz.lake_id == rec.lake_id[j]).any() else None)})
    res["known_lakes"] = known
    print(pd.DataFrame(known).to_string(index=False))

    json.dump(res, open(C.OUTPUTS / "validation.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "known_lakes"}, indent=1, default=str))


if __name__ == "__main__":
    main()
