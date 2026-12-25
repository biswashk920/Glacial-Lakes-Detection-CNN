"""Shared settings: paths, regions, bands."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"            # big files live outside the repo (d:/GlacierFind/data)
IMAGERY = DATA / "imagery"
PATCHES = DATA / "patches"
MODELS = DATA / "models"
OUTPUTS = ROOT / "outputs"
TRAIN_LAKES = ROOT / "labels" / "bhutan_lakes.shp"  # Bhutan lake polygons (labels)
ICIMOD_DIR = DATA / "icimod"

GEE_PROJECT = os.environ.get("EE_PROJECT")  # your Google Cloud project with Earth Engine enabled

# Sentinel-2 post-monsoon composite window (low cloud, lakes not frozen, minimal fresh snow)
S2_SEASON = ("09-20", "11-30")
EPOCHS = {"recent": (2023, 2024), "past": (2016, 2017)}

# Bands exported from GEE (all int16). Spectral bands are surface reflectance * 10000.
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12", "elev", "slope"]
SPECTRAL = ["B2", "B3", "B4", "B8", "B11", "B12"]

TILE_M = 10_000          # tile size in metres (1000 x 1000 px at 10 m)
SCALE = 10

# Regions: name -> (lon_min, lat_min, lon_max, lat_max, utm_epsg)
TRAIN_REGION = {"bhutan": (89.30, 27.20, 92.05, 28.30, 32646)}

NEPAL_BASINS = {
    "kanchenjunga": (87.70, 27.45, 88.20, 27.95, 32645),
    "arun_barun":   (87.00, 27.60, 87.60, 28.00, 32645),
    "khumbu":       (86.55, 27.70, 87.00, 28.10, 32645),
    "rolwaling":    (86.20, 27.80, 86.55, 28.10, 32645),
    "langtang":     (85.30, 28.05, 85.85, 28.40, 32645),
    "manang":       (83.80, 28.40, 84.60, 28.85, 32644),
    "humla":        (81.40, 29.70, 82.10, 30.25, 32644),
}

# Well-known lakes (name -> lon, lat, reference area km2 or None, reference). Reference areas are ICIMOD (2020)
# PDGL polygons (2015 Landsat); Tilicho and Gosaikunda are not in the PDGL list, so they have no reference area.
KNOWN_LAKES = {
    "Imja Tsho":       (86.925, 27.898, 1.373, "ICIMOD 2020 (2015 img)"),
    "Tsho Rolpa":      (86.476, 27.861, 1.605, "ICIMOD 2020 (2015 img)"),
    "Thulagi":         (84.485, 28.488, 0.926, "ICIMOD 2020 (2015 img)"),
    "Lower Barun":     (87.092, 27.798, 1.909, "ICIMOD 2020 (2015 img)"),
    "Lumding Tsho":    (86.612, 27.779, 1.219, "ICIMOD 2020 (2015 img)"),
    "Chamlang South":  (86.957, 27.783, 0.868, "ICIMOD 2020 (2015 img)"),
    "Galong Co (TAR)": (85.838, 28.322, 5.411, "ICIMOD 2020 (2015 img)"),
    "Tilicho":         (83.860, 28.684, None, "not in PDGL list"),
    "Gosaikunda":      (85.415, 28.083, None, "not in PDGL list"),
}
