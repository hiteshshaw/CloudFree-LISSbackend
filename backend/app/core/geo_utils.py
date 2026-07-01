"""
geo_utils.py
------------
Small shared helper library used by data_preprocessing, cloud_mask,
inference, and metrics. Keeping these in one place avoids re-implementing
"read GeoTIFF + keep its profile" logic in every script.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import rasterio
from rasterio.profiles import Profile

from app.config import NODATA_VALUE


def read_geotiff(path: str) -> Tuple[np.ndarray, dict]:
    """
    Read a GeoTIFF (or any rasterio-supported raster) into a numpy array.

    Returns
    -------
    image : np.ndarray, shape (H, W, C), dtype float32
        Band-last array so it plays nicely with OpenCV / Albumentations.
    profile : dict
        The rasterio profile (CRS, transform, dtype, etc.) so we can write
        the result back out with the same geospatial metadata later.
    """
    with rasterio.open(path) as src:
        # rasterio reads as (C, H, W) -> move channels last for image libs
        arr = src.read().astype(np.float32)
        arr = np.transpose(arr, (1, 2, 0))
        profile = src.profile.copy()
    return arr, profile


def write_geotiff(path: str, image: np.ndarray, profile: dict) -> None:
    """
    Write a (H, W, C) numpy array back out as a GeoTIFF, reusing a profile
    captured from read_geotiff() so CRS / transform / resolution survive.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    out_profile = profile.copy()
    out_profile.update(
        height=image.shape[0],
        width=image.shape[1],
        count=image.shape[2] if image.ndim == 3 else 1,
        dtype="float32",
    )

    arr = image if image.ndim == 3 else image[..., np.newaxis]
    arr = np.transpose(arr, (2, 0, 1))  # back to (C, H, W) for rasterio

    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(arr.astype(np.float32))


def make_fallback_profile(height: int, width: int, count: int) -> dict:
    """
    Build a minimal rasterio profile for cases where we have no real
    geospatial metadata (e.g. a plain PNG/JPG demo image). This lets every
    other function keep using the same "image + profile" interface even
    when there's nothing geospatial to preserve.
    """
    return {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": "float32",
        "crs": None,
        "transform": rasterio.Affine.identity(),
        "nodata": NODATA_VALUE,
    }


def normalize_bands(image: np.ndarray, per_band: bool = True) -> Tuple[np.ndarray, dict]:
    """
    Normalize raster bands to the [0, 1] range using min-max scaling.

    Parameters
    ----------
    image : (H, W, C) array, raw DN / reflectance values
    per_band : if True, each band is scaled independently (recommended for
        multispectral data where bands have different value ranges).

    Returns
    -------
    normalized : (H, W, C) float32 array in [0, 1]
    stats : dict of {band_index: (min, max)} so the scaling can be inverted
        later (e.g. when writing results back out in original DN units).
    """
    image = image.astype(np.float32)
    stats = {}

    if per_band:
        normalized = np.zeros_like(image)
        for b in range(image.shape[-1]):
            band = image[..., b]
            b_min, b_max = float(np.nanmin(band)), float(np.nanmax(band))
            stats[b] = (b_min, b_max)
            denom = (b_max - b_min) if (b_max - b_min) > 1e-6 else 1.0
            normalized[..., b] = (band - b_min) / denom
    else:
        g_min, g_max = float(np.nanmin(image)), float(np.nanmax(image))
        stats["global"] = (g_min, g_max)
        denom = (g_max - g_min) if (g_max - g_min) > 1e-6 else 1.0
        normalized = (image - g_min) / denom

    return np.clip(normalized, 0.0, 1.0), stats


def denormalize_bands(image: np.ndarray, stats: dict) -> np.ndarray:
    """Invert normalize_bands() using the stored per-band (min, max)."""
    image = image.astype(np.float32)
    if "global" in stats:
        g_min, g_max = stats["global"]
        return image * (g_max - g_min) + g_min

    out = np.zeros_like(image)
    for b, (b_min, b_max) in stats.items():
        out[..., b] = image[..., b] * (b_max - b_min) + b_min
    return out


def pad_to_multiple(image: np.ndarray, multiple: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Pad an (H, W, C) image with reflect-padding so H and W are both
    divisible by `multiple`. Needed before patching/tiling so the last
    row/column of patches isn't a ragged size.

    Returns the padded image and the (pad_h, pad_w) amounts added, so
    callers can crop them back off after reconstruction.
    """
    h, w = image.shape[:2]
    pad_h = (-h) % multiple
    pad_w = (-w) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return padded, (pad_h, pad_w)
