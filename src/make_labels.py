"""Rasterise the Bhutan lake polygons onto every downloaded training tile and assign a spatial split.

Label values: 1 = lake, 0 = not lake (inside a labelling survey footprint), 255 = ignore
(outside any survey footprint, or no satellite data).

Split: tiles are grouped into 30 x 30 km blocks and whole blocks go to train / val / test, so no
validation or test pixel is ever adjacent to (or overlapping) a training pixel. This fixes the
leakage in the original notebook (random split of 50 %-overlapping patches).
"""
import json
import zlib

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features as rfeat

from . import config as C
from .features import valid_mask
from .gee_download import survey_footprints

BLOCK_M = 30_000


def split_for(x, y):
    bx, by = x // BLOCK_M, y // BLOCK_M
    h = zlib.crc32(f"{bx}_{by}".encode()) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def clean_labels(raw, lab, min_px=50):
    """The Bhutan surveys miss many lakes (verified visually). Pixels of obvious, unlabelled open water are
    set to IGNORE (255) so the network is not trained to call real lakes 'background'.
    'Obvious water' = NDWI > 0.15 and MNDWI > 0.15 on a flat surface (< 12 deg), as a connected body
    >= 50 px (0.005 km2) that does not touch any labelled lake. Returns cleaned labels and #bodies masked."""
    from scipy import ndimage
    f = raw.astype(np.float32)
    b3, b8, b11 = f[1], f[3], f[4]
    ndwi = (b3 - b8) / (b3 + b8 + 1)
    mndwi = (b3 - b11) / (b3 + b11 + 1)
    water = (ndwi > 0.15) & (mndwi > 0.15) & (f[7] / 100 < 12)
    comp, n = ndimage.label(water)
    if n == 0:
        return lab.copy(), 0
    sizes = ndimage.sum(np.ones_like(comp), comp, np.arange(1, n + 1))
    touches = ndimage.maximum(lab == 1, comp, np.arange(1, n + 1))
    bad = np.flatnonzero((sizes >= min_px) & (touches == 0)) + 1
    out = lab.copy()
    m = np.isin(comp, bad)
    m = ndimage.binary_dilation(m, iterations=2)          # include shoreline mixed pixels
    out[m & (lab == 0)] = 255
    return out, len(bad)


def main():
    tile_dir = C.IMAGERY / "recent" / "bhutan"
    out_dir = C.PATCHES / "bhutan"
    out_dir.mkdir(parents=True, exist_ok=True)
    epsg = C.TRAIN_REGION["bhutan"][4]
    lakes = gpd.read_file(C.TRAIN_LAKES).to_crs(epsg)
    lakes["geometry"] = lakes.geometry.buffer(0)
    lakes = lakes[~lakes.geometry.is_empty]
    hulls = survey_footprints(epsg)

    index = []
    for tif in sorted(tile_dir.glob("*.tif")):
        _, xs, ys = tif.stem.rsplit("_", 2)
        x, y = int(xs), int(ys)
        with rasterio.open(tif) as src:
            raw = src.read()
            tr, shape = src.transform, (src.height, src.width)
        lake = rfeat.rasterize(((g, 1) for g in lakes.geometry), out_shape=shape, transform=tr, fill=0, dtype=np.uint8)
        inside = rfeat.rasterize(((g, 1) for g in hulls), out_shape=shape, transform=tr, fill=0, dtype=np.uint8)
        lab = np.where(inside == 1, lake, 255).astype(np.uint8)
        lab[~valid_mask(raw)] = 255
        if (lab != 255).mean() < 0.05:
            continue
        np.save(out_dir / f"{tif.stem}_raw.npy", raw)
        np.save(out_dir / f"{tif.stem}_lab.npy", lab)
        clean, n_unl = clean_labels(raw, lab)
        np.save(out_dir / f"{tif.stem}_labclean.npy", clean)
        index.append({"tile": tif.stem, "x": x, "y": y, "split": split_for(x, y),
                      "lake_px": int((lab == 1).sum()), "valid_px": int((lab != 255).sum()),
                      "unlabelled_water_bodies": n_unl})
    with open(out_dir / "index.json", "w") as f:
        json.dump(index, f, indent=1)
    for s in ("train", "val", "test"):
        sub = [r for r in index if r["split"] == s]
        print(f"{s:5s}: {len(sub):3d} tiles, lake px {sum(r['lake_px'] for r in sub):>9,}, "
              f"valid px {sum(r['valid_px'] for r in sub):>12,}, "
              f"unlabelled water bodies masked {sum(r['unlabelled_water_bodies'] for r in sub):,}")


if __name__ == "__main__":
    main()
