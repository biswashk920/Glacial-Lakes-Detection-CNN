"""Train a lightweight U-Net (MobileNetV2 encoder, ~6.6 M params) for glacial lake segmentation.

- random 256 px crops from whole Bhutan tiles (no pre-cut overlapping patches)
- 50 % of crops centred on a lake pixel, 50 % anywhere: the model sees plenty of negatives
  (shadow, snow, rivers, glacier ice), which the original positives-only patches never had
- loss = BCE + Dice, ignoring unlabelled pixels (255)
- mixed precision; early stopping on validation-block lake IoU

    python -m src.train --epochs 30
"""
import argparse
import json
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config as C
from .features import N_FEATURES, make_features

CROP = 256


def load_split(split, labels="lab"):
    """labels: 'lab' = raw survey labels, 'labclean' = unlabelled obvious water set to ignore."""
    idx = json.load(open(C.PATCHES / "bhutan" / "index.json"))
    tiles = [r for r in idx if r["split"] == split]
    raws = [np.load(C.PATCHES / "bhutan" / f"{r['tile']}_raw.npy") for r in tiles]
    labs = [np.load(C.PATCHES / "bhutan" / f"{r['tile']}_{labels}.npy") for r in tiles]
    return tiles, raws, labs


class CropDataset(Dataset):
    def __init__(self, raws, labs, n_samples, pos_frac=0.5, augment=True, seed=0):
        self.raws, self.labs = raws, labs
        self.n, self.pos_frac, self.augment = n_samples, pos_frac, augment
        self.lake_idx = [np.argwhere(l == 1) for l in labs]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = self.rng
        t = rng.integers(len(self.raws))
        raw, lab = self.raws[t], self.labs[t]
        H, W = lab.shape
        if rng.random() < self.pos_frac and len(self.lake_idx[t]):
            cy, cx = self.lake_idx[t][rng.integers(len(self.lake_idx[t]))]
            y0 = int(np.clip(cy - rng.integers(CROP), 0, H - CROP))
            x0 = int(np.clip(cx - rng.integers(CROP), 0, W - CROP))
        else:
            y0, x0 = rng.integers(H - CROP + 1), rng.integers(W - CROP + 1)
        r = raw[:, y0:y0 + CROP, x0:x0 + CROP].copy()
        m = lab[y0:y0 + CROP, x0:x0 + CROP].copy()
        if self.augment:
            # radiometric jitter (different illumination / atmosphere / epochs)
            r[:6] = np.clip(r[:6] * rng.uniform(0.85, 1.15) + rng.normal(0, 150), 0, 32000).astype(np.int16)
            k = rng.integers(4)
            r, m = np.rot90(r, k, (1, 2)), np.rot90(m, k)
            if rng.random() < 0.5:
                r, m = r[:, :, ::-1], m[:, ::-1]
        x = make_features(np.ascontiguousarray(r))
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(m).astype(np.int64))

    def worker_init(self, wid):
        self.rng = np.random.default_rng(int(torch.initial_seed()) % 2**32)


def build_model(pretrained=True):
    return smp.Unet("mobilenet_v2", encoder_weights="imagenet" if pretrained else None,
                    in_channels=N_FEATURES, classes=1)


def masked_loss(logits, target):
    valid = (target != 255).float()
    t = (target == 1).float()
    lg = logits[:, 0]
    bce = (F.binary_cross_entropy_with_logits(lg, t, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(lg) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict_array(model, feats, device, win=512, overlap=64):
    """Sliding-window probability map for a (C,H,W) feature array; blends overlaps."""
    model.eval()
    C_, H, W = feats.shape
    pad_h, pad_w = (-H) % 32, (-W) % 32
    f = np.pad(feats, ((0, 0), (0, pad_h + win), (0, pad_w + win)), mode="reflect")
    prob = np.zeros((H + pad_h + win, W + pad_w + win), np.float32)
    cnt = np.zeros_like(prob)
    step = win - overlap
    for y in range(0, H, step):
        for x in range(0, W, step):
            patch = torch.from_numpy(f[None, :, y:y + win, x:x + win]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = torch.sigmoid(model(patch))[0, 0].float().cpu().numpy()
            prob[y:y + win, x:x + win] += out
            cnt[y:y + win, x:x + win] += 1
    return (prob / np.maximum(cnt, 1))[:H, :W]


def evaluate(model, raws, labs, device, thr=0.5):
    tp = fp = fn = 0
    for raw, lab in zip(raws, labs):
        prob = predict_array(model, make_features(raw), device)
        v = lab != 255
        p, t = (prob > thr) & v, (lab == 1) & v
        tp += int((p & t).sum()); fp += int((p & ~t).sum()); fn += int((~p & t).sum())
    iou = tp / max(tp + fp + fn, 1)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"iou": iou, "f1": f1, "precision": prec, "recall": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300, help="batches per epoch")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--max-epoch-sec", type=float, default=600, help="abort if an epoch is slower than this")
    a = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tr_raw, tr_lab = load_split("train", "labclean")
    _, va_raw, va_lab = load_split("val", "labclean")
    print(f"train tiles {len(tr_raw)}, val tiles {len(va_raw)}, device {device}", flush=True)

    ds = CropDataset(tr_raw, tr_lab, a.iters * a.bs)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=0, pin_memory=True)
    model = build_model().to(device)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.iters, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    C.MODELS.mkdir(parents=True, exist_ok=True)
    best, bad, hist = -1, 0, []
    for ep in range(a.epochs):
        model.train()
        t0, run = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = masked_loss(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        m = evaluate(model, va_raw, va_lab, device)
        dt = time.time() - t0
        hist.append({"epoch": ep + 1, "loss": run / a.iters, **m, "sec": dt})
        print(f"ep {ep+1:2d} loss {run/a.iters:.4f} | val IoU {m['iou']:.3f} F1 {m['f1']:.3f} "
              f"P {m['precision']:.3f} R {m['recall']:.3f} | {dt:.0f}s", flush=True)
        if m["iou"] > best:
            best, bad = m["iou"], 0
            torch.save(model.state_dict(), C.MODELS / "unet_mnv2.pth")
        else:
            bad += 1
        json.dump(hist, open(C.MODELS / "train_history.json", "w"), indent=1)
        if dt > a.max_epoch_sec:
            print("EPOCH TOO SLOW -> stop; use the pixel classifier fallback (src.pixel_baseline)", flush=True)
            break
        if bad >= a.patience:
            print("early stop", flush=True)
            break
    print("best val IoU", best, flush=True)


if __name__ == "__main__":
    main()
