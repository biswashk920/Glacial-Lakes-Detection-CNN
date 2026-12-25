"""Ancillary rasters per Nepal basin for the GLOF hazard/exposure analysis (all from GEE):

- glacier.tif : GLIMS glacier outlines rasterised at 30 m (1 = glacier)
- flowdir.tif : HydroSHEDS 3 arc-second D8 flow direction (ESRI codes), to trace a flood path downstream
- pop.tif     : WorldPop 2020 population per ~90 m cell, to count people along that path
- elev90.tif  : HydroSHEDS conditioned DEM, for elevation along the path

The grid extends well south of each basin box because floods travel 50-100 km down-valley.

    python -m src.gee_ancillary
"""
import io

import ee
import numpy as np
import rasterio

from . import config as C

RES90 = 1 / 1200  # 3 arc-seconds in degrees


def fetch(img, bbox, res, path):
    lon0, lat0, lon1, lat1 = bbox
    w, h = int(round((lon1 - lon0) / res)), int(round((lat1 - lat0) / res))
    req = {"expression": img, "fileFormat": "GEO_TIFF",
           "grid": {"dimensions": {"width": w, "height": h},
                    "affineTransform": {"scaleX": res, "shearX": 0, "translateX": lon0,
                                        "shearY": 0, "scaleY": -res, "translateY": lat1},
                    "crsCode": "EPSG:4326"}}
    data = ee.data.computePixels(req)
    with rasterio.MemoryFile(io.BytesIO(data)) as mf, mf.open() as src:
        arr, prof = src.read(), src.profile
    prof.update(driver="GTiff", compress="deflate", nodata=None)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)
    return arr.shape


def chunked_fetch(img, bbox, res, path, max_px=4_000_000):
    """computePixels has a size cap; split tall/wide grids into strips and stitch."""
    lon0, lat0, lon1, lat1 = bbox
    w, h = int(round((lon1 - lon0) / res)), int(round((lat1 - lat0) / res))
    n = int(np.ceil(w * h / max_px))
    if n <= 1:
        return fetch(img, bbox, res, path)
    rows = int(np.ceil(h / n))
    parts = []
    for i in range(n):
        top = lat1 - i * rows * res
        bot = max(lat0, top - rows * res)
        p = path.with_name(path.stem + f"_part{i}.tif")
        fetch(img, (lon0, bot, lon1, top), res, p)
        with rasterio.open(p) as s:
            parts.append(s.read())
            prof = s.profile
        p.unlink()
    arr = np.concatenate(parts, axis=1)
    prof.update(height=arr.shape[1], transform=rasterio.transform.from_origin(lon0, lat1, res, res))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)
    return arr.shape


def main():
    ee.Initialize(project=C.GEE_PROJECT)
    glims = ee.FeatureCollection("GLIMS/20230607")
    flowdir = ee.Image("WWF/HydroSHEDS/03DIR").select("b1")
    dem = ee.Image("WWF/HydroSHEDS/03CONDEM").select("b1")
    # GHSL 2020 population (built-up-constrained; WorldPop's unconstrained layer smears Khumbu villages
    # such as Namche to ~20 people). Aggregated (sum) onto the 3" grid.
    ghsl = (ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP").filter(ee.Filter.eq("system:index", "2020"))
            .first().select("population_count"))
    buildings = ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons")

    for name, (lon0, lat0, lon1, lat1, _) in C.NEPAL_BASINS.items():
        out = C.DATA / "ancillary" / name
        out.mkdir(parents=True, exist_ok=True)
        core = (lon0, lat0, lon1, lat1)
        ext = (lon0 - 0.3, lat0 - 0.9, lon1 + 0.3, lat1 + 0.1)  # flood-path domain
        g = glims.filterBounds(ee.Geometry.Rectangle(list(core)))
        gl = (ee.Image(0).byte().paint(g, 1)).rename("glacier")
        print(name, "glacier", chunked_fetch(gl, core, 1 / 3600, out / "glacier.tif"), flush=True)
        print(name, "flowdir", chunked_fetch(flowdir.toInt16(), ext, RES90, out / "flowdir.tif"), flush=True)
        print(name, "elev90", chunked_fetch(dem.toInt16(), ext, RES90, out / "elev90.tif"), flush=True)
        grid = ee.Projection("EPSG:4326").atScale(92.6)
        pop90 = ghsl.unmask(0).reduceResolution(ee.Reducer.sum(), maxPixels=1024).reproject(grid)
        print(name, "pop", chunked_fetch(pop90.toFloat(), ext, RES90, out / "pop.tif"), flush=True)
        bl = (buildings.filterBounds(ee.Geometry.Rectangle(list(ext)))
              .filter(ee.Filter.gte("confidence", 0.7))
              .map(lambda f: ee.Feature(f.geometry().centroid(1), {"one": 1})))
        bimg = bl.reduceToImage(["one"], ee.Reducer.sum()).unmask(0).reproject(grid).toInt16()
        print(name, "buildings", chunked_fetch(bimg, ext, RES90, out / "buildings.tif"), flush=True)


if __name__ == "__main__":
    main()
