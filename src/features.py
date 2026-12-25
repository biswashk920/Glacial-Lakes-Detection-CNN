"""Turn the raw 8-band GEE tile (int16) into normalised model features.

Channels (10): B2 B3 B4 B8 B11 B12 (TOA reflectance), NDWI, MNDWI, elevation, slope.
NDWI/MNDWI make water explicit; elevation and slope let the network reject the classic
false positives of water mapping in the Himalaya: terrain shadow on steep slopes, and
valley rivers/paddy fields far below the glacial zone.
"""
import numpy as np

N_FEATURES = 10
FEATURE_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12", "NDWI", "MNDWI", "elev", "slope"]


def make_features(raw: np.ndarray) -> np.ndarray:
    """raw: (8, H, W) int16 [B2,B3,B4,B8,B11,B12,elev,slope*100] -> (10, H, W) float32."""
    raw = raw.astype(np.float32)
    refl = np.clip(raw[:6] / 10000.0, 0, 1.5)
    b3, b8, b11 = refl[1], refl[3], refl[4]
    eps = 1e-4
    ndwi = (b3 - b8) / (b3 + b8 + eps)
    mndwi = (b3 - b11) / (b3 + b11 + eps)
    elev = (raw[6] - 4000.0) / 1500.0
    slope = raw[7] / 100.0 / 45.0
    out = np.concatenate([refl * 2.0 - 0.5, ndwi[None], mndwi[None], elev[None], slope[None]], axis=0)
    return out.astype(np.float32)


def valid_mask(raw: np.ndarray) -> np.ndarray:
    """Pixels with real Sentinel-2 data (composite had at least one clear observation)."""
    return raw[:6].sum(axis=0) > 0
