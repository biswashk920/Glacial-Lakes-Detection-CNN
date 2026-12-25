# Glacial Lake Watch: Nepal 🏔️💧

**Mapping glacial lakes across seven Nepal Himalaya basins from free Sentinel-2 imagery with a 6.6 M-parameter U-Net,
measuring their change since 2016, and ranking them for glacial lake outburst flood (GLOF) risk, validated against ICIMOD's national inventory.**

👉 **Project site:** https://biswashk920.github.io/Glacial-Lakes-Detection-CNN/ (served from [`docs/`](docs/))

<p align="center"><img src="docs/img/change_examples.jpg" width="100%" alt="2016 vs 2024 lake outlines"></p>

## Why

When Himalayan glaciers retreat, meltwater pools behind loose moraine dams. A dam failure (the 1985 Dig Tsho flood, the 2016 Bhote Koshi flood, the
2023 Thame flood) sends a wall of water and debris tens of kilometres downstream. National inventories exist but take years
to update. This project shows that a **small model on free imagery** can map lakes, track their growth and flag the ones worth a
field visit, **in a region it was never trained on.**

## Headline results

<!-- RESULTS:START -->
**Nepal (2023–24):** 1,420 glacial lakes mapped (94.36 km²) across 7 basins; lake area **+3.0 %** since 2016–17; **178** lakes appeared since 2016.

**Independent check vs ICIMOD (2020) potentially dangerous lakes** (model never saw a Nepal label):

* **28 / 28** PDGL lakes in the study basins detected
* area agreement (our 2016–17 map vs ICIMOD's 2015 mapping): **R² = 0.999**, median area error **4.2 %**, median polygon IoU **0.858**
* hazard ranking: ICIMOD's dangerous lakes sit in our **top 13 %** (median, of 633 lakes ≥ 0.02 km²); Tsho Rolpa ranks **#1** for risk, Thulagi **#5**

**Held-out Bhutan blocks** (30 km blocks never used in training; "clean" = clearly visible lakes missing from the survey are ignored):

| Model | Params | IoU (clean) | F1 (clean) | IoU (raw labels) | Recall |
|---|---|---|---|---|---|
| **U-Net v2 (ours)** | 6.6 M | 0.816 | 0.898 | 0.611 | 0.935 |
| v1 DeepLabV3-ResNet50 ¹ | 39.6 M | 0.811 | 0.895 | 0.644 | 0.904 |
| NDWI threshold (tuned) | – | 0.720 | 0.837 | 0.567 | 0.754 |
| LightGBM pixel classifier | – | 0.715 | 0.834 | 0.552 | 0.910 |

¹ v1's training patches covered these blocks, so its score is optimistic. Object-level recall of the U-Net: **100 %** of lakes > 0.1 km², **99 %** of 0.01–0.1 km², 74 % of 0.003–0.01 km².
<!-- RESULTS:END -->

## How it works

| Step | What | Script |
|---|---|---|
| 1 | Sentinel-2 L1C post-monsoon median composites (Cloud Score+ masked), 10 m UTM tiles, + GLO-30 DEM/slope, from Google Earth Engine. **The same recipe** for Bhutan (training), Nepal (inference), 2016–17 and 2023–24. | `src/gee_download.py` |
| 2 | Rasterise 1,802 Bhutan lake polygons; negatives only inside each survey's footprint; clearly visible but unlabelled lakes are *ignored*, not punished; **spatial 30 km block split** train/val/test | `src/make_labels.py` |
| 3 | U-Net + MobileNetV2 encoder, 10 channels (6 bands + NDWI + MNDWI + elevation + slope), BCE + Dice, AMP, about 2 min/epoch on a laptop RTX 4050 | `src/train.py` |
| 4 | Honest test on held-out blocks vs NDWI threshold, LightGBM, and the v1 DeepLabV3 | `src/evaluate_test.py`, `src/baselines.py`, `src/eval_v1.py` |
| 5 | Sliding-window inference over 7 Nepal basins, both epochs → lake polygons (≥ 0.003 km², ≥ 3,000 m) | `src/predict.py` |
| 6 | GLIMS glacier contact, steep-slope ring, HydroSHEDS D8 60 km flood path, GHSL population and Google Open Buildings on the valley floor → hazard × exposure ranking | `src/gee_ancillary.py`, `src/hazard.py` |
| 7 | Independent validation vs ICIMOD (2020) PDGL + well-known lakes | `src/validate.py` |
| 8 | Website data export, figures, notebook | `src/build_site.py`, `src/figures.py`, `notebooks/` |

## What changed from v1 (2025)

The v1 notebook ([`legacy/`](legacy/)) trained DeepLabV3-ResNet50 (39.6 M params) and reported **F1 = 0.977**. That number was inflated:

* patches overlapped by 50 % and were **randomly** split, so validation pixels had been seen in training;
* only patches **containing lakes** were kept, so the model never learned what shadow, snow or rivers look like;
* inference ran on a **38 m** Nepal image with a different stretch than the **10 m** training image, which produced "lakes" of 54 km² made of valley shadow.

v2 fixes the evaluation first (spatial blocks, negatives, label cleaning, identical preprocessing everywhere), then swaps in a model that is 6× lighter.

## Reproduce

```bash
conda env create -f environment.yml && conda activate glacierlakes
earthengine authenticate && export EE_PROJECT=<your-gcp-project>
python -m src.gee_download --region bhutan --epoch recent --only-labelled
python -m src.gee_download --region all-nepal --epoch recent
python -m src.gee_download --region all-nepal --epoch past
python -m src.gee_ancillary
python -m src.make_labels && python -m src.train && python -m src.evaluate_test
python -m src.baselines
python -m src.predict --epoch recent && python -m src.predict --epoch past
python -m src.hazard && python -m src.validate
python -m src.figures && python -m src.build_site
```

Imagery (about 6 GB) is written to `../data/` (outside the repo). The trained weights are in [`models/unet_mnv2.pth`](models/) (26 MB).
ICIMOD's PDGL shapefile must be downloaded manually from [ICIMOD RDS](https://rds.icimod.org/metadata/799aab42-e816-4e7d-87bb-8b2147eb6a1a) into `../data/icimod/pdgl/`.

## Outputs

* `outputs/lakes_recent.geojson`, `outputs/lakes_past.geojson`: every detected lake, both epochs
* `outputs/lakes_hazard.geojson`: lakes ≥ 0.02 km² with growth, glacier contact, slope, exposure and risk rank
* `outputs/flood_paths.geojson`: traced 60 km downstream paths
* `outputs/validation*.json|csv`, `outputs/test_metrics.json`, `outputs/baselines_test.json`

## Limitations

Frozen, turbid or shadowed lakes can be missed. The Bhutan labels are incomplete, so raw-label precision is a lower bound. ICIMOD mapped on
2015 Landsat (30 m), so some disagreement is real change. Flood paths are D8 at 90 m and say nothing about flood volume. The risk score is a
transparent screening heuristic, **not an early-warning system**.

## Data & credits

Copernicus Sentinel-2 (ESA) · Cloud Score+ (Google) · Copernicus GLO-30 DEM · GLIMS · HydroSHEDS (WWF) · GHSL population (JRC) ·
Google Open Buildings v3 · Bhutan lake polygons from national/basin freshwater surveys.

ICIMOD outlines in `docs/data/icimod_pdgl.json` are redistributed under CC BY 4.0 with this citation:
ICIMOD. (2020). *Potentially dangerous glacial lakes in the Koshi, Gandaki, and Karnali river basins of Nepal, the Tibet Autonomous Region of China, and India* [Data set]. ICIMOD. https://doi.org/10.26066/RDS.1971950
