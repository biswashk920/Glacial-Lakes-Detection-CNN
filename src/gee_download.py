"""Download cloud-free Sentinel-2 post-monsoon composites (+ DEM, slope) from Google Earth Engine.

Every region and every epoch goes through *exactly* the same processing (Sentinel-2 L1C TOA
harmonized, Cloud Score+ masking, median, 10 m UTM grid), so the Bhutan training images, the
Nepal inference images and the 2016 vs 2024 epochs are directly comparable.

L1C/TOA is used instead of L2A/SR because SR is not available in GEE over Nepal before ~2019,
and change detection needs a consistent product back to 2016.

Usage:
    python -m src.gee_download --region bhutan --epoch recent --only-labelled
    python -m src.gee_download --region all-nepal --epoch recent
    python -m src.gee_download --region all-nepal --epoch past
"""
import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import box

from . import config as C


def s2_composite(bbox, years, season=C.S2_SEASON):
    region = ee.Geometry.Rectangle(list(bbox))
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    # one collection with an OR date filter (merge() would rename system:index and break linkCollection)
    date_f = ee.Filter.Or(*[ee.Filter.date(f"{y}-{season[0]}", f"{y}-{season[1]}") for y in years])
    imgs = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
            .filterBounds(region)
            .filter(date_f)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60)))
    imgs = imgs.linkCollection(cs, ["cs_cdf"])
    # keep only clear pixels (cs_cdf close to 1 = clear); median is robust to residual cloud/shadow
    imgs = imgs.map(lambda im: im.updateMask(im.select("cs_cdf").gte(0.6)))
    s2 = imgs.select(C.SPECTRAL).median()
    dem = (ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic()
           .setDefaultProjection("EPSG:4326", None, 30))
    slope = ee.Terrain.slope(dem)
    img = s2.addBands(dem.rename("elev")).addBands(slope.multiply(100).rename("slope"))  # slope in 0.01 deg
    return img.select(C.BANDS).unmask(0).toInt16()


def tiles_for_region(bbox, epsg, tile_m=C.TILE_M):
    lon0, lat0, lon1, lat1 = bbox
    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tf.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0 = np.floor(min(xs) / tile_m) * tile_m
    y0 = np.floor(min(ys) / tile_m) * tile_m
    return [(int(x), int(y)) for x in np.arange(x0, max(xs), tile_m) for y in np.arange(y0, max(ys), tile_m)]


def fetch_tile(img, x, y, epsg, path, tile_m=C.TILE_M, scale=C.SCALE, retries=5):
    n = tile_m // scale
    req = {
        "expression": img,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": n, "height": n},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": x,
                                "shearY": 0, "scaleY": -scale, "translateY": y + tile_m},
            "crsCode": f"EPSG:{epsg}",
        },
    }
    for k in range(retries):
        try:
            data = ee.data.computePixels(req)
            with rasterio.MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
                arr = src.read()
                prof = src.profile
            prof.update(driver="GTiff", compress="deflate", predictor=2, tiled=True,
                        blockxsize=256, blockysize=256, nodata=None)
            tmp = path.with_suffix(".part")
            with rasterio.open(tmp, "w", **prof) as dst:
                dst.write(arr)
                dst.descriptions = tuple(C.BANDS)
            tmp.replace(path)
            return path
        except Exception:  # rate limits / transient errors
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


def survey_footprints(epsg):
    """Convex hull (+1 km) of each labelling survey: inside it, unlabelled pixels are trusted negatives."""
    lakes = gpd.read_file(C.TRAIN_LAKES).to_crs(epsg)
    lakes["geometry"] = lakes.geometry.buffer(0)
    hulls = lakes.dissolve("layer").convex_hull.buffer(1000)
    return gpd.GeoSeries(hulls.values, crs=epsg)


def download_region(name, bbox_epsg, epoch, only_labelled=False, workers=8):
    *bbox, epsg = bbox_epsg
    out_dir = C.IMAGERY / epoch / name
    out_dir.mkdir(parents=True, exist_ok=True)
    img = s2_composite(bbox, C.EPOCHS[epoch])
    tiles = tiles_for_region(bbox, epsg)
    if only_labelled:
        hulls = survey_footprints(epsg)
        tiles = [(x, y) for x, y in tiles if hulls.intersects(box(x, y, x + C.TILE_M, y + C.TILE_M)).any()]

    todo = [(x, y) for x, y in tiles if not (out_dir / f"{name}_{x}_{y}.tif").exists()]
    print(f"[{epoch}/{name}] {len(tiles)} tiles, {len(todo)} to download (EPSG:{epsg})", flush=True)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_tile, img, x, y, epsg, out_dir / f"{name}_{x}_{y}.tif"): (x, y) for x, y in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                print("  FAILED", futs[f], str(e)[:200], flush=True)
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True, help="bhutan | <basin name> | all-nepal")
    ap.add_argument("--epoch", default="recent", choices=list(C.EPOCHS))
    ap.add_argument("--only-labelled", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ee.Initialize(project=C.GEE_PROJECT)
    if a.region == "bhutan":
        download_region("bhutan", C.TRAIN_REGION["bhutan"], a.epoch, only_labelled=a.only_labelled, workers=a.workers)
    else:
        names = list(C.NEPAL_BASINS) if a.region == "all-nepal" else a.region.split(",")
        for n in names:
            download_region(n, C.NEPAL_BASINS[n], a.epoch, workers=a.workers)
