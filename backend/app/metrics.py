"""
metrics.py
----------
Stage 6: quantitative evaluation of a reconstruction against a reference
(ground truth) image.

Implements:
    - PSNR  : Peak Signal-to-Noise Ratio (dB) — overall fidelity.
    - SSIM  : Structural Similarity Index — perceptual/structural fidelity.
    - RMSE  : Root Mean Squared Error.
    - MAE   : Mean Absolute Error.
    - SAM   : Spectral Angle Mapper (degrees) — spectral fidelity per pixel,
              important for multispectral data since it captures whether
              the *shape* of the spectral signature was preserved, not
              just brightness.
    - NDVI difference : mean absolute difference in NDVI between
              reconstruction and reference — a domain-specific sanity
              check that vegetation signal wasn't hallucinated/destroyed.

All functions accept (H, W, C) float arrays in [0, 1] unless noted.
"""

from typing import Dict, Optional

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio in dB. Higher is better."""
    return float(peak_signal_noise_ratio(target, pred, data_range=data_range))


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """
    Structural Similarity Index, averaged across channels for multi-band
    imagery. Range [-1, 1], higher is better (1 = identical).
    """
    channel_axis = -1 if pred.ndim == 3 else None
    return float(structural_similarity(target, pred, data_range=data_range, channel_axis=channel_axis))


def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Root Mean Squared Error. Lower is better."""
    return float(np.sqrt(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)))


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean Absolute Error. Lower is better."""
    return float(np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64))))


def compute_sam(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """
    Spectral Angle Mapper, in degrees, averaged over all pixels.

    For each pixel, treats the per-band values as a vector and measures the
    angle between the predicted and target spectral vectors. Captures
    *spectral shape* fidelity independent of overall brightness — useful
    for multispectral cloud-removal where getting the right band ratios
    (e.g. vegetation vs soil signature) matters as much as raw intensity.

    Lower is better (0 = perfect spectral match).
    """
    pred_flat = pred.reshape(-1, pred.shape[-1]).astype(np.float64)
    target_flat = target.reshape(-1, target.shape[-1]).astype(np.float64)

    dot = np.sum(pred_flat * target_flat, axis=1)
    pred_norm = np.linalg.norm(pred_flat, axis=1)
    target_norm = np.linalg.norm(target_flat, axis=1)

    cos_angle = dot / (pred_norm * target_norm + eps)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_angle))

    return float(np.mean(angles_deg))


def compute_ndvi(image: np.ndarray, red_band: int, nir_band: int, eps: float = 1e-8) -> np.ndarray:
    """
    NDVI = (NIR - Red) / (NIR + Red).

    band indices follow the (H, W, C) array's channel ordering — for a
    LISS-IV Green/Red/NIR product that's typically red_band=1, nir_band=2.
    """
    red = image[..., red_band].astype(np.float64)
    nir = image[..., nir_band].astype(np.float64)
    return (nir - red) / (nir + red + eps)


def compute_ndvi_difference(
    pred: np.ndarray, target: np.ndarray, red_band: int = 1, nir_band: int = 2
) -> float:
    """
    Mean absolute difference in NDVI between reconstruction and reference.
    Lower is better — large values mean the reconstruction is distorting
    vegetation signal even if raw pixel error looks acceptable.
    """
    ndvi_pred = compute_ndvi(pred, red_band, nir_band)
    ndvi_target = compute_ndvi(target, red_band, nir_band)
    return float(np.mean(np.abs(ndvi_pred - ndvi_target)))


def evaluate_all(
    pred: np.ndarray,
    target: np.ndarray,
    red_band: int = 1,
    nir_band: int = 2,
    cloud_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute the full metrics suite at once. If `cloud_mask` is provided,
    also reports metrics restricted to the cloud-occluded region only —
    the part of the image that actually required generative reconstruction
    (full-image metrics are dominated by the unchanged clear-sky pixels).
    """
    results = {
        "psnr": compute_psnr(pred, target),
        "ssim": compute_ssim(pred, target),
        "rmse": compute_rmse(pred, target),
        "mae": compute_mae(pred, target),
        "sam_degrees": compute_sam(pred, target),
        "ndvi_difference": compute_ndvi_difference(pred, target, red_band, nir_band),
    }

    if cloud_mask is not None and cloud_mask.sum() > 0:
        ys, xs = np.where(cloud_mask > 0)
        pred_region = pred[ys, xs]
        target_region = target[ys, xs]
        results["cloud_region_mae"] = compute_mae(pred_region, target_region)
        results["cloud_region_rmse"] = compute_rmse(pred_region, target_region)
        results["cloud_region_sam_degrees"] = compute_sam(pred_region, target_region)
        results["cloud_coverage_percent"] = float(cloud_mask.mean() * 100.0)

    return {k: round(v, 5) for k, v in results.items()}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    target = rng.uniform(0, 1, size=(128, 128, 3)).astype(np.float32)
    pred = np.clip(target + rng.normal(0, 0.05, size=target.shape), 0, 1).astype(np.float32)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:90, 30:100] = 1

    print(evaluate_all(pred, target, cloud_mask=mask))
