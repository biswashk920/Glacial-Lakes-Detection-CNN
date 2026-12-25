"""Builds notebooks/Glacial_Lake_Watch.ipynb (a readable walk-through of the results).
Run:  python notebooks/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/Glacial_Lake_Watch.ipynb
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Glacial Lake Watch: Nepal (v2)

This notebook walks through the results of the pipeline in `src/` (the heavy lifting, including GEE downloads, training and
inference, lives in scripts; this notebook only reads their outputs).

1. Data: Sentinel-2 composites (GEE), Bhutan labels, the spatial split
2. Model: lightweight U-Net, training curve, held-out test vs baselines vs v1
3. Nepal: detected lakes, 2016 → 2024 change
4. GLOF screening: flood paths, exposure, ranking
5. Independent validation against ICIMOD (2020)"""),
code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, geopandas as gpd, matplotlib.pyplot as plt
from src import config as C
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
OUT = C.OUTPUTS"""),
md("## 1 · Data\nEach training tile is a 10 × 10 km Sentinel-2 L1C median composite (post-monsoon 2023–24) with 8 bands. Tiles are grouped into 30 km blocks, and whole blocks go to train/val/test."),
code("""idx = pd.DataFrame(json.load(open(C.PATCHES / "bhutan" / "index.json")))
display(idx.groupby("split").agg(tiles=("tile","size"), lake_px=("lake_px","sum"), unlabelled_bodies_masked=("unlabelled_water_bodies","sum")))
fig, ax = plt.subplots(figsize=(7,4))
for s, c in [("train","#39c6ff"),("val","#ffb020"),("test","#ff3b5c")]:
    d = idx[idx.split==s]; ax.scatter(d.x/1000, d.y/1000, s=40, marker="s", c=c, label=s)
ax.set_xlabel("UTM 46N easting (km)"); ax.set_ylabel("northing (km)"); ax.legend(); ax.set_title("Spatial split of Bhutan tiles"); plt.show()"""),
code("""from src.train import load_split
tiles, raws, labs = load_split("val")
i = int(np.argmax([(l==1).sum() for l in labs])); r = raws[i].astype(float)
rgb = np.clip(np.dstack([r[3], r[2], r[1]]) / np.percentile(r[[1,2,3]], 99), 0, 1)
fig, ax = plt.subplots(1, 2, figsize=(12, 6)); ax[0].imshow(rgb); ax[0].set_title(tiles[i]["tile"])
o = rgb.copy(); o[labs[i]==1] = [0,.9,1]; o[labs[i]==255] *= .35; ax[1].imshow(o); ax[1].set_title("labels (cyan), ignored (dark)")
[a.axis("off") for a in ax]; plt.show()"""),
md("## 2 · Model\nU-Net + MobileNetV2 encoder, 10 input channels (6 bands + NDWI + MNDWI + elevation + slope), 6.6 M parameters."),
code("""h = pd.DataFrame(json.load(open(C.MODELS / "train_history.json")))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(h.epoch, h.loss); ax[0].set_title("training loss (BCE + Dice)")
for k in ["iou","f1","precision","recall"]: ax[1].plot(h.epoch, h[k], label=k)
ax[1].legend(); ax[1].set_title("validation blocks (cleaned labels)"); plt.show()
print("mean epoch time: %.0f s" % h.sec.mean())"""),
code("""t = json.load(open(OUT / "test_metrics.json")); b = json.load(open(OUT / "baselines_test.json"))
rows = {"U-Net v2 (ours)": t, "LightGBM pixel": b.get("lightgbm_pixel"), "NDWI threshold": b.get("ndwi_threshold"), "v1 DeepLabV3*": b.get("v1_deeplab")}
tab = pd.DataFrame({k: {**{m: v[m] for m in ["iou","f1","precision","recall"]}, **{"clean_"+m: v["clean"][m] for m in ["iou","f1","precision","recall"]}} for k, v in rows.items() if v}).T.round(3)
display(tab)
print("* v1 was trained on patches drawn from the whole Bhutan image, so it has seen these test blocks; its score is optimistic.")
display(pd.DataFrame(t["object_recall"]).T)"""),
md("## 3 · Nepal: detected lakes and change since 2016"),
code("""summ = json.load(open(OUT / "summary.json"))
bb = pd.DataFrame(summ["by_basin"]).T.add_suffix("_2024").join(pd.DataFrame(summ["by_basin_past"]).T.add_suffix("_2016"))
bb["area_change_%"] = (100 * (bb.area_km2_2024 - bb.area_km2_2016) / bb.area_km2_2016).round(1)
display(bb)
print({k: v for k, v in summ.items() if not k.startswith("by_basin")})"""),
code("""rec = gpd.read_file(OUT / "lakes_recent.geojson"); haz = gpd.read_file(OUT / "lakes_hazard.geojson")
fig, axs = plt.subplots(2, 4, figsize=(18, 9))
for ax, (b, v) in zip(axs.ravel(), C.NEPAL_BASINS.items()):
    rec[rec.basin==b].plot(ax=ax, color="#39c6ff", lw=0)
    h = haz[(haz.basin==b) & (haz.risk_rank<=60)]
    h.plot(ax=ax, color=h.priority.map({"High":"#ff3b5c","Medium":"#ffb020"}).fillna("#39c6ff"))
    ax.set_xlim(v[0], v[2]); ax.set_ylim(v[1], v[3]); ax.set_title(b); ax.set_aspect("equal")
axs.ravel()[-1].axis("off"); plt.suptitle("Detected lakes 2023–24 (red/orange = top-20 / top-60 risk)"); plt.show()"""),
code("""from IPython.display import Image
Image(filename=str(C.ROOT / "docs" / "img" / "change_examples.jpg"))"""),
md("## 4 · GLOF screening: top 20"),
code("""cols = ["risk_rank","lake_id","basin","area_km2","area_2016_km2","growth_pct","lake_type","glacier_dist_m","steep_frac",
        "pop_exposed","bldg_exposed","first_settlement_km","hazard_score","exposure_score","risk_score"]
haz.sort_values("risk_rank")[cols].head(20)"""),
md("## 5 · Independent validation against ICIMOD (2020)"),
code("""v = json.load(open(OUT / "validation.json"))
print(json.dumps(v["pdgl"], indent=1))
display(pd.DataFrame(v["pdgl_table"]))
display(pd.DataFrame(v["known_lakes"]))
print(v.get("inventory_2016epoch", v.get("inventory")))"""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path(__file__).with_name("Glacial_Lake_Watch.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("written")
