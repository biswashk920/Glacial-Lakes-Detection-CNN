"""Export compact web data for the GitHub Pages site (docs/).

    python -m src.build_site
"""
import json
import shutil

import geopandas as gpd

from . import config as C

DOCS = C.ROOT / "docs"
WEB = DOCS / "data"


def write_geojson(gdf, path, cols, simplify_m=8, precision=5):
    g = gdf[cols + ["geometry"]].copy()
    g["geometry"] = g.to_crs(32645).geometry.simplify(simplify_m).to_crs(4326)
    g = g[~g.geometry.is_empty]
    gj = json.loads(g.to_json(drop_id=True))

    def rnd(c):
        if isinstance(c, (list, tuple)):
            return [rnd(x) for x in c]
        return round(c, precision) if isinstance(c, float) else c

    for f in gj["features"]:
        f["geometry"]["coordinates"] = rnd(f["geometry"]["coordinates"])
        f["properties"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f["properties"].items()}
    path.write_text(json.dumps(gj, separators=(",", ":")))
    print(path.name, len(gj["features"]), f"{path.stat().st_size/1e6:.2f} MB")


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    haz = gpd.read_file(C.OUTPUTS / "lakes_hazard.geojson")
    rec = gpd.read_file(C.OUTPUTS / "lakes_recent_with_change.geojson")
    past = gpd.read_file(C.OUTPUTS / "lakes_past.geojson")
    paths = gpd.read_file(C.OUTPUTS / "flood_paths.geojson")
    pdgl = gpd.read_file(C.ICIMOD_DIR / "pdgl" / "PDGLs.shp").to_crs(4326)

    write_geojson(haz, WEB / "lakes_hazard.json",
                  ["lake_id", "basin", "area_km2", "area_2016_km2", "growth_pct", "new_since_2016", "elev_m",
                   "glacier_dist_m", "lake_type", "steep_frac", "pop_exposed", "bldg_exposed", "first_settlement_km",
                   "hazard_score", "exposure_score", "risk_score", "risk_rank", "hazard_rank", "priority", "lon", "lat"])
    small = rec[rec.area_km2 < 0.02]
    write_geojson(small, WEB / "lakes_small.json", ["lake_id", "area_km2"], simplify_m=10, precision=5)
    write_geojson(past, WEB / "lakes_2016.json", ["area_km2"], simplify_m=10)
    top = paths[paths.risk_rank <= 60]
    write_geojson(top, WEB / "flood_paths.json", ["lake_id", "risk_rank"], simplify_m=50, precision=4)
    write_geojson(pdgl, WEB / "icimod_pdgl.json", ["GL_ID", "Rank", "Area", "Country", "Sub_Basin"], simplify_m=5)

    for f in ["summary.json", "validation.json", "baselines_test.json"]:
        if (C.OUTPUTS / f).exists():
            shutil.copy(C.OUTPUTS / f, WEB / f)
    hist = C.MODELS / "train_history.json"
    if hist.exists():
        shutil.copy(hist, WEB / "train_history.json")
    if (C.OUTPUTS / "test_metrics.json").exists():
        shutil.copy(C.OUTPUTS / "test_metrics.json", WEB / "test_metrics.json")
    basins = {k: list(v[:4]) for k, v in C.NEPAL_BASINS.items()}
    (WEB / "basins.json").write_text(json.dumps(basins))


if __name__ == "__main__":
    main()
