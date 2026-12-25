"""Score the ORIGINAL v1 model (DeepLabV3-ResNet50, best_model_12.pth, F1 0.977 in the old notebook) on the
same held-out Bhutan test blocks, using its own input (the original 8-bit B8-B4-B3 composite), with the
exact v1 preprocessing (ImageNet mean/std) and v1 sliding window (256 px, stride 128, argmax averaging).

    python -m src.eval_v1 --v1-model "D:/ML_Learn/Deep learning/best_model_12.pth" --v1-image "D:/ML_Learn/Deep learning/wb_fcc_bhu_all.tif"
"""
import argparse
import json

import numpy as np
import rasterio
import torch
from rasterio.warp import Resampling, reproject
from torchvision.models.segmentation import deeplabv3_resnet50

from . import config as C
from .baselines import scores, summarise
from .train import load_split

MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


@torch.no_grad()
def v1_predict(model, img, device, ps=256, stride=128):
    _, H, W = img.shape
    out = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    for r in list(range(0, H - ps + 1, stride)) + [H - ps]:
        for c in list(range(0, W - ps + 1, stride)) + [W - ps]:
            p = img[:, r:r + ps, c:c + ps]
            if not p.any():
                continue
            t = torch.from_numpy(((p.astype(np.float32) / 255.0 - MEAN) / STD)[None]).to(device)
            pred = model(t)["out"].argmax(1)[0].cpu().numpy()
            out[r:r + ps, c:c + ps] += pred; cnt[r:r + ps, c:c + ps] += 1
    return (out / np.maximum(cnt, 1)) > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-model", required=True)
    ap.add_argument("--v1-image", required=True)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2).to(device).eval()
    model.load_state_dict(torch.load(a.v1_model, map_location=device, weights_only=True))

    tiles, _, labs = load_split("test")
    _, _, clns = load_split("test", "labclean")
    tot, totc = np.zeros(3, int), np.zeros(3, int)
    src = rasterio.open(a.v1_image)
    for t, lab, cln in zip(tiles, labs, clns):
        with rasterio.open(C.IMAGERY / "recent" / "bhutan" / f"{t['tile']}.tif") as s:
            tr, crs = s.transform, s.crs
        img = np.zeros((3, 1000, 1000), np.uint8)
        for b in range(3):
            reproject(rasterio.band(src, b + 1), img[b], dst_transform=tr, dst_crs=crs, resampling=Resampling.bilinear)
        lab, cln = lab.copy(), cln.copy()
        lab[~img.any(0)] = 255   # outside the v1 image footprint
        cln[~img.any(0)] = 255
        p = v1_predict(model, img, device)
        tot += scores(p, lab); totc += scores(p, cln)
    res = {**summarise(*tot), "clean": summarise(*totc),
           "note": "v1 was trained on patches drawn from the whole Bhutan image, including these blocks"}
    print("v1 DeepLabV3 on held-out test blocks:", res)
    path = C.OUTPUTS / "baselines_test.json"
    base = json.load(open(path)) if path.exists() else {}
    base["v1_deeplab"] = res
    json.dump(base, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
