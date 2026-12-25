"""Figures for the site/README: 2016/17 vs 2023/24 Sentinel-2 crops with predicted lake outlines.

    python -m src.figures
"""
import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.windows import from_bounds

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .predict import basin_mosaic

OUT = C.ROOT / "docs" / "img"


def crop(epoch, basin, x, y, half=1500):
    raw, tr, crs = basin_mosaic(epoch, basin)
    win = from_bounds(x - half, y - half, x + half, y + half, tr)
    r0, c0 = int(win.row_off), int(win.col_off)
    n = int(2 * half / C.SCALE)
    sub = raw[:, max(r0, 0):r0 + n, max(c0, 0):c0 + n].astype(float)
    rgb = np.dstack([sub[3], sub[2], sub[1]])
    rgb = np.clip(rgb / np.percentile(rgb, 99.5), 0, 1)
    ext = (tr[2] + c0 * C.SCALE, tr[2] + (c0 + n) * C.SCALE, tr[5] - (r0 + n) * C.SCALE, tr[5] - r0 * C.SCALE)
    return rgb, ext, crs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    haz = gpd.read_file(C.OUTPUTS / "lakes_hazard.geojson")
    rec = gpd.read_file(C.OUTPUTS / "lakes_recent.geojson")
    past = gpd.read_file(C.OUTPUTS / "lakes_past.geojson")

    named = {"Imja Tsho": (86.925, 27.898), "Tsho Rolpa": (86.476, 27.861), "Thulagi": (84.485, 28.488)}
    picks = []
    for name, (lo, la) in named.items():
        d = haz.to_crs(32645).distance(gpd.GeoSeries.from_xy([lo], [la], crs=4326).to_crs(32645).iloc[0])
        if d.min() < 500:
            picks.append((name, haz.loc[d.idxmin()]))
    growers = haz[(haz.area_km2 > 0.1)].sort_values("growth_km2", ascending=False)
    for _, r in growers.iterrows():
        if len(picks) >= 6:
            break
        if all(r.lake_id != p[1].lake_id for p in picks):
            picks.append((f"Fast grower #{len(picks) - len(named) + 1}", r))

    fig, axs = plt.subplots(2, len(picks), figsize=(3.6 * len(picks), 7.6))
    for k, (name, r) in enumerate(picks):
        basin = r.basin
        epsg = C.NEPAL_BASINS[basin][4]
        pt = gpd.GeoSeries.from_xy([r.lon], [r.lat], crs=4326).to_crs(epsg).iloc[0]
        half = max(1200, int(np.sqrt(r.area_km2) * 1000 * 1.3))
        for row, (epoch, lakes, label) in enumerate([("past", past, "2016–17"), ("recent", rec, "2023–24")]):
            rgb, ext, crs = crop(epoch, basin, pt.x, pt.y, half)
            ax = axs[row, k]
            ax.imshow(rgb, extent=ext)
            lakes.to_crs(crs).boundary.plot(ax=ax, color="#00e5ff" if row else "#ffd400", lw=1.2)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(""); ax.set_ylabel("")
            a = r.area_2016_km2 if row == 0 else r.area_km2
            ax.set_title(f"{name}\n{label}: {a:.2f} km²" if row == 0 else f"{label}: {a:.2f} km²", fontsize=10)
    plt.suptitle("Same model, same processing, two epochs (Sentinel-2 B8-B4-B3; outlines = model prediction)", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / "change_examples.jpg", dpi=80, bbox_inches="tight")
    print("saved", OUT / "change_examples.jpg")


if __name__ == "__main__":
    main()
