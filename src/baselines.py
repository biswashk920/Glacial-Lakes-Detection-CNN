"""Baselines on the same spatial test blocks as the U-Net:

1. NDWI threshold (+ slope < 10 deg): the classic water index approach (McFeeters 1996),
   threshold tuned on the validation blocks.
2. LightGBM pixel classifier on the same 10 per-pixel features plus 3x3/7x7 local means
   (cheap context). This is also the fallback if CNN training were too slow.

    python -m src.baselines
"""
import json

import lightgbm as lgb
import numpy as np
from scipy import ndimage

from . import config as C
from .features import make_features
from .train import load_split


def scores(pred, lab):
    v = lab != 255
    p, t = pred & v, (lab == 1) & v
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    return tp, fp, fn


def summarise(tp, fp, fn):
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"iou": float(tp / max(tp + fp + fn, 1)), "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
            "precision": float(prec), "recall": float(rec)}


def ndwi_pred(raw, thr):
    f = make_features(raw)
    return (f[6] > thr) & (raw[7] / 100.0 < 10)


def pixel_feats(raw):
    f = make_features(raw)
    ctx = [ndimage.uniform_filter(f[i], s) for i in (3, 6, 7) for s in (3, 7)]  # B8, NDWI, MNDWI context
    return np.concatenate([f, np.stack(ctx)], 0)


def main():
    _, tr_raw, tr_lab = load_split("train", "labclean")
    _, va_raw, va_lab = load_split("val")
    _, te_raw, te_lab = load_split("test")
    _, _, te_cln = load_split("test", "labclean")
    _, _, va_lab = load_split("val", "labclean")   # tune thresholds on cleaned val (same as the U-Net)
    res = {}

    # 1. NDWI: tune threshold on val
    best = max(np.arange(-0.1, 0.6, 0.05),
               key=lambda t: summarise(*np.sum([scores(ndwi_pred(r, t), l) for r, l in zip(va_raw, va_lab)], 0))["iou"])
    preds = [ndwi_pred(r, best) for r in te_raw]
    res["ndwi_threshold"] = {"threshold": round(float(best), 2),
                             **summarise(*np.sum([scores(p, l) for p, l in zip(preds, te_lab)], 0)),
                             "clean": summarise(*np.sum([scores(p, l) for p, l in zip(preds, te_cln)], 0))}
    print("NDWI", res["ndwi_threshold"], flush=True)

    # 2. LightGBM on sampled pixels (balanced-ish)
    rng = np.random.default_rng(0)
    X, y = [], []
    for r, l in zip(tr_raw, tr_lab):
        f = pixel_feats(r).reshape(16, -1).T
        lab = l.reshape(-1)
        pos, neg = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
        sel = np.concatenate([rng.choice(pos, min(len(pos), 4000), replace=False) if len(pos) else [],
                              rng.choice(neg, min(len(neg), 8000), replace=False)]).astype(int)
        X.append(f[sel]); y.append(lab[sel])
    X, y = np.concatenate(X), np.concatenate(y)
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                             colsample_bytree=0.8, verbose=-1)
    clf.fit(X, y)
    proba = lambda r, l: clf.predict_proba(pixel_feats(r).reshape(16, -1).T)[:, 1].reshape(l.shape)
    va_p = [proba(r, l) for r, l in zip(va_raw, va_lab)]   # balanced training -> tune threshold on val
    thr = max(np.arange(0.3, 0.96, 0.05),
              key=lambda t: summarise(*np.sum([scores(p > t, l) for p, l in zip(va_p, va_lab)], 0))["iou"])
    tot, totc = np.zeros(3, int), np.zeros(3, int)
    for r, l, lc in zip(te_raw, te_lab, te_cln):
        p = proba(r, l) > thr
        tot += scores(p, l); totc += scores(p, lc)
    res["lightgbm_pixel"] = {"threshold": round(float(thr), 2), **summarise(*tot), "clean": summarise(*totc)}
    print("LightGBM", res["lightgbm_pixel"], flush=True)

    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = C.OUTPUTS / "baselines_test.json"
    old = json.load(open(path)) if path.exists() else {}
    old.update(res)  # keep v1_deeplab if eval_v1 already ran
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
