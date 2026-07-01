"""
cloud_mask.py
-------------
Stage 2: produce a binary cloud mask for a given image.

Two paths are supported:
    1. Automatic demo mask: simple brightness thresholding + morphology.
       Clouds in optical imagery are usually bright & low-texture, so this
       is a fast, dependency-light stand-in for a real cloud classifier
       (e.g. Fmask, s2cloudless) — good enough for a hackathon demo.
    2. User-uploaded mask: if the user already has a mask (hand-drawn,
       from another tool, etc.) we just validate/resize/binarize it
       instead of recomputing one.

Masks are saved as both PNG (quick preview, 0/255) and GeoTIFF (0/1,
geospatially registered if the source image had geospatial metadata).
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from app.config import MASK_DIR, BRIGHTNESS_THRESHOLD, MASK_MORPH_KERNEL
from app.core.geo_utils import write_geotiff, make_fallback_profile


def compute_brightness_mask(
    image: np.ndarray,
    threshold: float = BRIGHTNESS_THRESHOLD,
    morph_kernel: int = MASK_MORPH_KERNEL,
) -> np.ndarray:
    """
    Generate a binary cloud mask using brightness thresholding.

    Parameters
    ----------
    image : (H, W, C) array, normalized to [0, 1] (use normalize_bands first).
    threshold : brightness above which a pixel is considered "cloud".
    morph_kernel : size of the morphological close/open kernel used to
        remove salt-and-pepper noise and fill small holes in the mask.

    Returns
    -------
    mask : (H, W) uint8 array, values are 0 (clear) or 1 (cloud).

    Notes
    -----
    This is intentionally simple — clouds are usually bright across all
    visible/NIR bands, so mean brightness is a reasonable, fast heuristic
    for demo purposes. A production system would use a trained cloud
    classifier (e.g. Fmask/s2cloudless) or thermal/SWIR bands instead.
    """
    if image.max() > 1.5:  # caller passed raw DN values instead of normalized
        image = image / max(image.max(), 1e-6)

    brightness = np.mean(image, axis=-1)

    # Also reward *low texture* regions: clouds are flat/bright while
    # bright soil or sand tends to have more local variance.
    local_std = cv2.blur((brightness - cv2.blur(brightness, (9, 9))) ** 2, (9, 9)) ** 0.5
    flatness_bonus = np.clip(1.0 - local_std * 8.0, 0.0, 1.0)

    cloud_score = 0.8 * brightness + 0.2 * flatness_bonus
    mask = (cloud_score > threshold).astype(np.uint8)

    # Morphological cleanup: close small gaps, then open to drop speckle noise.
    if morph_kernel > 1:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask.astype(np.uint8)


def load_user_mask(mask_path: str, target_shape: Tuple[int, int]) -> np.ndarray:
    """
    Load a user-uploaded mask (PNG/JPG/TIFF), resize it to match the image,
    and binarize it (any nonzero pixel = cloud).
    """
    raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Could not read uploaded mask at {mask_path}")

    if raw.shape != target_shape:
        raw = cv2.resize(raw, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)

    return (raw > 0).astype(np.uint8)


def get_cloud_mask(
    image: np.ndarray,
    user_mask_path: Optional[str] = None,
    threshold: float = BRIGHTNESS_THRESHOLD,
) -> np.ndarray:
    """
    Unified entry point used by the API: prefer a user-uploaded mask if
    one was provided, otherwise fall back to automatic brightness
    thresholding.
    """
    if user_mask_path is not None:
        return load_user_mask(user_mask_path, image.shape[:2])
    return compute_brightness_mask(image, threshold=threshold)


def save_mask(
    mask: np.ndarray,
    name: str,
    profile: Optional[dict] = None,
    out_dir: str = MASK_DIR,
) -> Tuple[str, str]:
    """
    Save a binary mask as both a PNG preview (0/255, easy to eyeball) and
    a GeoTIFF (0/1, geospatially registered if `profile` is given).

    Returns (png_path, tif_path).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    png_path = out_dir / f"{name}_mask.png"
    tif_path = out_dir / f"{name}_mask.tif"

    cv2.imwrite(str(png_path), (mask * 255).astype(np.uint8))

    if profile is None:
        profile = make_fallback_profile(mask.shape[0], mask.shape[1], 1)
    write_geotiff(str(tif_path), mask.astype(np.float32)[..., np.newaxis], profile)

    print(f"[cloud_mask] Saved mask -> {png_path.name}, {tif_path.name} "
          f"(cloud coverage: {mask.mean() * 100:.1f}%)")
    return str(png_path), str(tif_path)


def cloud_coverage_percent(mask: np.ndarray) -> float:
    """Simple convenience metric: % of pixels flagged as cloud."""
    return float(mask.mean() * 100.0)


if __name__ == "__main__":
    # Tiny smoke test using a synthetic bright-patch image.
    demo = np.random.default_rng(0).uniform(0.1, 0.4, size=(256, 256, 3)).astype(np.float32)
    demo[64:160, 64:200] = 0.9  # inject a bright "cloud" patch
    mask = compute_brightness_mask(demo)
    save_mask(mask, "demo_scene")
