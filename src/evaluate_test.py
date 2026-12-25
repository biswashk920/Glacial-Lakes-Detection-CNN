"""Final, one-time evaluation of the best U-Net on the held-out Bhutan TEST blocks + example figure.

    python -m src.evaluate_test
"""
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .features import make_features
from .train import build_model, evaluate, load_split, predict_array


def object_recall(model, raws, labs, device, min_px=30):
    """Share of labelled lakes (>= 0.003 km2) of which >= 50 % of pixels are predicted, by size class."""
    from scipy import ndimage
    bins = {"0.003-0.01 km2": (30, 100), "0.01-0.1 km2": (100, 1000), ">0.1 km2": (1000, 10**9)}
    hit = {k: [0, 0] for k in bins}
    for raw, lab in zip(raws, labs):
        p = predict_array(model, make_features(raw), device) > 0.5
        comp, n = ndimage.label(lab == 1)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        size = ndimage.sum(np.ones_like(comp), comp, idx)
        frac = ndimage.mean(p, comp, idx)
        for s, f in zip(size, frac):
            for k, (lo, hi) in bins.items():
                if lo <= s < hi:
                    hit[k][0] += int(f >= 0.5); hit[k][1] += 1
    return {k: {"detected": a, "total": b, "recall": round(a / max(b, 1), 3)} for k, (a, b) in hit.items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(C.MODELS / "unet_mnv2.pth", map_location=device, weights_only=True))
    tiles, raws, labs = load_split("test")
    _, _, clns = load_split("test", "labclean")
    m = {k: round(v, 4) for k, v in evaluate(model, raws, labs, device).items()}
    m["clean"] = {k: round(v, 4) for k, v in evaluate(model, raws, clns, device).items()}
    m["object_recall"] = object_recall(model, raws, labs, device)
    m["n_test_tiles"] = len(tiles)
    m["params_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    print("TEST", m)
    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(C.OUTPUTS / "test_metrics.json", "w"), indent=1)

    order = np.argsort([-(l == 1).sum() for l in labs])[:4]
    fig, axs = plt.subplots(3, 4, figsize=(16, 12))
    for k, i in enumerate(order):
        raw, lab = raws[i], labs[i]
        prob = predict_array(model, make_features(raw), device)
        rgb = np.dstack([raw[3], raw[2], raw[1]]).astype(float)
        rgb = np.clip(rgb / np.percentile(rgb, 99), 0, 1)
        axs[0, k].imshow(rgb); axs[0, k].set_title(f"Sentinel-2 (B8-B4-B3) {tiles[i]['tile']}", fontsize=9)
        ref = rgb.copy(); ref[lab == 1] = [0, 0.9, 1]; ref[lab == 255] *= 0.35
        axs[1, k].imshow(ref); axs[1, k].set_title("Reference lakes (cyan); grey = unlabelled", fontsize=9)
        pr = rgb.copy(); p = prob > 0.5; t = lab == 1
        pr[p & t] = [0, 0.9, 1]; pr[p & ~t & (lab != 255)] = [1, 0.2, 0.6]; pr[~p & t] = [1, 0.85, 0]
        axs[2, k].imshow(pr); axs[2, k].set_title("Prediction: hit cyan, false + magenta, missed yellow", fontsize=9)
    for a in axs.ravel():
        a.axis("off")
    plt.tight_layout()
    out = C.ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "test_examples.jpg", dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()
