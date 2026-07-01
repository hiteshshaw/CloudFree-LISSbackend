"""
dataset.py
----------
PyTorch Dataset for training the cloud-removal U-Net.

Since paired (cloudy, cloud-free) LISS-IV imagery is hard to come by, we
train with *synthetic* clouds: take a cloud-free patch, synthetically
occlude part of it with a randomly shaped cloud-like mask, and train the
model to recover the original clean patch. This is the standard approach
used in cloud-removal literature when paired real data is scarce.

Improvements over the original version:
    - Perlin-noise-based cloud textures for more natural shapes
    - Multiple cloud types: thin cirrus, thick cumulus, overcast haze
    - Cloud shadows (darkened offset regions)
    - Variable opacity and color tinting
    - Controllable coverage range (5%-80%)
    - Stronger augmentation pipeline
    - Epoch-level re-randomization for more training variety
"""

import random
from pathlib import Path
from typing import List, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from app.config import PATCH_DIR, PATCH_SIZE


# ── Perlin noise for natural cloud textures ──────────────────────────────────

def _fade(t: np.ndarray) -> np.ndarray:
    """Smoothstep fade function for Perlin noise."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def generate_perlin_noise_2d(shape: Tuple[int, int], res: Tuple[int, int],
                              rng: np.random.Generator = None) -> np.ndarray:
    """
    Generate 2D Perlin noise. Returns values roughly in [-1, 1].

    Parameters
    ----------
    shape : (H, W) output size
    res : (grid_h, grid_w) number of Perlin grid cells — lower = smoother,
          higher = more detail
    """
    rng = rng or np.random.default_rng()
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])

    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1

    # Random gradient vectors at each grid point
    angles = 2 * np.pi * rng.random((res[0] + 1, res[1] + 1))
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

    # Tile indices
    tile_y = np.arange(shape[0]) // d
    tile_x = np.arange(shape[1]) // d

    g00 = gradients[tile_y][:, tile_x]
    g10 = gradients[tile_y + 1][:, tile_x]
    g01 = gradients[tile_y][:, tile_x + 1]
    g11 = gradients[tile_y + 1][:, tile_x + 1]

    # Fractional position within each cell
    fy = grid[:shape[0], :shape[1], 0]
    fx = grid[:shape[0], :shape[1], 1]

    # Dot products
    n00 = g00[..., 0] * fx + g00[..., 1] * fy
    n10 = g10[..., 0] * fx + g10[..., 1] * (fy - 1)
    n01 = g01[..., 0] * (fx - 1) + g01[..., 1] * fy
    n11 = g11[..., 0] * (fx - 1) + g11[..., 1] * (fy - 1)

    # Interpolate
    u = _fade(fx)
    v = _fade(fy)

    return _lerp(
        _lerp(n00, n10, v),
        _lerp(n01, n11, v),
        u,
    )


def generate_fractal_noise_2d(shape: Tuple[int, int], res: Tuple[int, int],
                               octaves: int = 4, persistence: float = 0.5,
                               rng: np.random.Generator = None) -> np.ndarray:
    """
    Multi-octave fractal Perlin noise (fBm). Produces natural-looking
    cloud-like textures at multiple spatial frequencies.
    """
    rng = rng or np.random.default_rng()
    noise = np.zeros(shape)
    frequency = 1
    amplitude = 1.0

    for _ in range(octaves):
        current_res = (int(res[0] * frequency), int(res[1] * frequency))
        # Ensure we can evenly divide
        current_shape = (
            shape[0] - shape[0] % (shape[0] // max(current_res[0], 1)),
            shape[1] - shape[1] % (shape[1] // max(current_res[1], 1)),
        )
        if current_res[0] >= shape[0] or current_res[1] >= shape[1]:
            break
        try:
            octave_noise = generate_perlin_noise_2d(shape, current_res, rng=rng)
            noise += amplitude * octave_noise
        except (ValueError, ZeroDivisionError):
            break
        amplitude *= persistence
        frequency *= 2

    # Normalize to [0, 1]
    nmin, nmax = noise.min(), noise.max()
    if nmax - nmin > 1e-6:
        noise = (noise - nmin) / (nmax - nmin)
    return noise.astype(np.float32)


# ── Synthetic cloud mask generation ──────────────────────────────────────────

def generate_synthetic_cloud_mask(
    size: int = PATCH_SIZE,
    cloud_type: str = "auto",
    target_coverage: float = None,
    num_blobs: int = None,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Generate a plausible-looking cloud mask. Multiple cloud types are
    supported for training diversity:

    - "cumulus": thick, blobby clouds (Gaussian blobs — original approach)
    - "cirrus": thin, wispy clouds (stretched Perlin noise, low opacity)
    - "overcast": large-scale haze covering most of the image
    - "patchy": many small scattered cloud patches
    - "auto": randomly picks one of the above

    Returns a (size, size) float32 mask in [0, 1] (soft edges preserved).
    """
    rng = rng or np.random.default_rng()

    if cloud_type == "auto":
        cloud_type = rng.choice(["cumulus", "cirrus", "overcast", "patchy"],
                                 p=[0.35, 0.25, 0.15, 0.25])

    if target_coverage is None:
        # Different cloud types have different natural coverage ranges
        coverage_ranges = {
            "cumulus": (0.10, 0.50),
            "cirrus": (0.15, 0.60),
            "overcast": (0.50, 0.85),
            "patchy": (0.05, 0.35),
        }
        lo, hi = coverage_ranges.get(cloud_type, (0.10, 0.50))
        target_coverage = rng.uniform(lo, hi)

    if cloud_type == "cumulus":
        mask = _generate_cumulus_mask(size, num_blobs, rng)
    elif cloud_type == "cirrus":
        mask = _generate_cirrus_mask(size, rng)
    elif cloud_type == "overcast":
        mask = _generate_overcast_mask(size, rng)
    elif cloud_type == "patchy":
        mask = _generate_patchy_mask(size, rng)
    else:
        mask = _generate_cumulus_mask(size, num_blobs, rng)

    # Adjust coverage to roughly match target by thresholding
    mask = _adjust_coverage(mask, target_coverage)

    # Light blur to soften edges like real cloud boundaries
    blur_size = rng.choice([7, 11, 15, 21])
    mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)
    return np.clip(mask, 0, 1).astype(np.float32)


def _generate_cumulus_mask(size: int, num_blobs: int = None,
                            rng: np.random.Generator = None) -> np.ndarray:
    """Thick, blobby cumulus-type clouds using overlapping Gaussians."""
    rng = rng or np.random.default_rng()
    num_blobs = num_blobs or rng.integers(3, 8)

    mask = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]

    for _ in range(num_blobs):
        cx, cy = rng.uniform(0, size, size=2)
        sigma_x = rng.uniform(size * 0.10, size * 0.35)
        sigma_y = rng.uniform(size * 0.10, size * 0.35)
        angle = rng.uniform(0, np.pi)

        x_rot = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
        y_rot = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
        blob = np.exp(-(x_rot ** 2 / (2 * sigma_x ** 2) + y_rot ** 2 / (2 * sigma_y ** 2)))
        mask = np.maximum(mask, blob)

    return mask


def _generate_cirrus_mask(size: int, rng: np.random.Generator = None) -> np.ndarray:
    """Thin, wispy cirrus clouds using stretched fractal noise."""
    rng = rng or np.random.default_rng()
    try:
        # Low-frequency Perlin noise stretched in one direction for wispy look
        res = rng.choice([2, 3, 4])
        noise = generate_fractal_noise_2d((size, size), (res, res), octaves=4,
                                           persistence=0.6, rng=rng)
        # Stretch in a random direction by squishing one axis
        stretch = rng.uniform(0.3, 0.7)
        angle = rng.uniform(0, np.pi)
        # Apply directional emphasis via anisotropic blur
        ksize = int(size * stretch) | 1  # ensure odd
        ksize = min(ksize, size - 1) | 1
        if angle < np.pi / 2:
            noise = cv2.GaussianBlur(noise, (ksize, 3), 0)
        else:
            noise = cv2.GaussianBlur(noise, (3, ksize), 0)
    except (ValueError, ZeroDivisionError):
        noise = _generate_cumulus_mask(size, rng=rng)

    return np.clip(noise, 0, 1).astype(np.float32)


def _generate_overcast_mask(size: int, rng: np.random.Generator = None) -> np.ndarray:
    """Large-scale overcast/haze covering most of the image."""
    rng = rng or np.random.default_rng()
    try:
        noise = generate_fractal_noise_2d((size, size), (2, 2), octaves=5,
                                           persistence=0.5, rng=rng)
    except (ValueError, ZeroDivisionError):
        noise = np.ones((size, size), dtype=np.float32) * 0.7

    # Shift distribution upward so most pixels are cloudy
    noise = np.clip(noise * 0.6 + 0.5, 0, 1)
    return noise.astype(np.float32)


def _generate_patchy_mask(size: int, rng: np.random.Generator = None) -> np.ndarray:
    """Many small scattered cloud patches."""
    rng = rng or np.random.default_rng()
    num_patches = rng.integers(8, 20)

    mask = np.zeros((size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]

    for _ in range(num_patches):
        cx, cy = rng.uniform(0, size, size=2)
        sigma = rng.uniform(size * 0.03, size * 0.12)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        mask = np.maximum(mask, blob * rng.uniform(0.5, 1.0))

    return mask


def _adjust_coverage(mask: np.ndarray, target_coverage: float) -> np.ndarray:
    """Threshold the soft mask to approximately hit a target cloud coverage %."""
    # Binary search for the right threshold
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        coverage = (mask > mid).mean()
        if coverage > target_coverage:
            lo = mid
        else:
            hi = mid
    # Apply soft threshold (sigmoid-ish) rather than hard binary
    steepness = 10.0
    return 1.0 / (1.0 + np.exp(-steepness * (mask - (lo + hi) / 2)))


# ── Cloud compositing ────────────────────────────────────────────────────────

def apply_synthetic_cloud(
    clean_image: np.ndarray,
    cloud_mask_soft: np.ndarray,
    cloud_brightness: float = 0.9,
    add_shadow: bool = True,
    add_tint: bool = True,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Composite a synthetic cloud onto a clean image with realistic effects:

    - Brightness: clouds wash out the signal underneath
    - Shadow: darkened region offset from the cloud (simulates cast shadow)
    - Color tint: slight blue/gray/warm tinting (real clouds aren't pure white)

    clean_image : (H, W, C) in [0, 1]
    cloud_mask_soft : (H, W) in [0, 1], from generate_synthetic_cloud_mask
    """
    rng = rng or np.random.default_rng()
    h, w = clean_image.shape[:2]
    c = clean_image.shape[2] if clean_image.ndim == 3 else 1

    alpha = cloud_mask_soft[..., np.newaxis]

    # Cloud color: mostly white but with slight tinting for realism
    if add_tint and c >= 3:
        tint_type = rng.choice(["white", "warm", "cool", "gray"], p=[0.4, 0.2, 0.2, 0.2])
        if tint_type == "white":
            cloud_color = np.ones(c, dtype=np.float32) * cloud_brightness
        elif tint_type == "warm":
            cloud_color = np.array([cloud_brightness * 1.02,
                                     cloud_brightness * 0.98,
                                     cloud_brightness * 0.93][:c], dtype=np.float32)
        elif tint_type == "cool":
            cloud_color = np.array([cloud_brightness * 0.95,
                                     cloud_brightness * 0.97,
                                     cloud_brightness * 1.02][:c], dtype=np.float32)
        else:  # gray
            gray_level = cloud_brightness * rng.uniform(0.7, 0.9)
            cloud_color = np.ones(c, dtype=np.float32) * gray_level
    else:
        cloud_color = np.ones(c, dtype=np.float32) * cloud_brightness

    cloud_layer = np.ones_like(clean_image) * cloud_color

    # Add some texture to the cloud layer itself (clouds aren't uniformly bright)
    try:
        texture = generate_fractal_noise_2d((h, w), (4, 4), octaves=3,
                                             persistence=0.4, rng=rng)
        texture = texture[..., np.newaxis] * 0.1  # subtle variation
        cloud_layer = np.clip(cloud_layer + texture, 0, 1)
    except (ValueError, ZeroDivisionError):
        pass

    # Composite cloud onto image
    cloudy = clean_image * (1 - alpha) + cloud_layer * alpha

    # Add cloud shadow: darkened region offset from the cloud
    if add_shadow and rng.random() > 0.3:
        shadow_offset_y = int(rng.uniform(5, 25))
        shadow_offset_x = int(rng.uniform(-15, 15))
        shadow_strength = rng.uniform(0.1, 0.3)

        # Shift the cloud mask to create shadow position
        shadow_mask = np.zeros_like(cloud_mask_soft)
        src_y1 = max(0, -shadow_offset_y)
        src_y2 = min(h, h - shadow_offset_y)
        src_x1 = max(0, -shadow_offset_x)
        src_x2 = min(w, w - shadow_offset_x)
        dst_y1 = max(0, shadow_offset_y)
        dst_y2 = min(h, h + shadow_offset_y)
        dst_x1 = max(0, shadow_offset_x)
        dst_x2 = min(w, w + shadow_offset_x)

        sh = min(src_y2 - src_y1, dst_y2 - dst_y1)
        sw = min(src_x2 - src_x1, dst_x2 - dst_x1)
        if sh > 0 and sw > 0:
            shadow_mask[dst_y1:dst_y1 + sh, dst_x1:dst_x1 + sw] = \
                cloud_mask_soft[src_y1:src_y1 + sh, src_x1:src_x1 + sw]
            # Shadow only where there's NO cloud above (shadow is cast on the ground)
            shadow_mask = shadow_mask * (1 - cloud_mask_soft)
            shadow_mask = cv2.GaussianBlur(shadow_mask, (21, 21), 0)
            shadow_alpha = shadow_mask[..., np.newaxis] * shadow_strength
            cloudy = cloudy * (1 - shadow_alpha)

    return np.clip(cloudy, 0, 1).astype(np.float32)


# ── Augmentation pipeline ────────────────────────────────────────────────────

def get_train_augmentations() -> A.Compose:
    """
    Strong augmentation pipeline to maximize diversity from limited data.
    Cloud synthesis happens *after* augmentation so cloud shapes stay varied
    across epochs even for the same base patch.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.15, rotate_limit=45,
            border_mode=cv2.BORDER_REFLECT_101, p=0.4,
        ),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=0.3),
        A.GaussNoise(var_limit=(5.0, 30.0), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.15),
        A.CoarseDropout(max_holes=5, max_height=16, max_width=16,
                        min_holes=1, min_height=4, min_width=4, p=0.15),
    ])


# ── Dataset ──────────────────────────────────────────────────────────────────

class CloudRemovalDataset(Dataset):
    """
    Loads cloud-free .npy patches (produced by data_preprocessing.py),
    applies augmentation, then synthesizes a cloud occlusion on the fly.

    Each sample returns:
        model_input : (in_channels, H, W) = concat([cloudy_image, mask])
        target      : (out_channels, H, W) = original clean image
        mask        : (1, H, W) = the synthetic cloud mask (for masked loss)
    """

    def __init__(
        self,
        patch_dir: str = PATCH_DIR,
        augment: bool = True,
        seed: int = 0,
        epoch_multiplier: int = 4,
    ):
        self.patch_paths: List[Path] = sorted(Path(patch_dir).glob("*.npy"))
        if not self.patch_paths:
            raise FileNotFoundError(
                f"No .npy patches found in {patch_dir}. Run data_preprocessing.py first."
            )
        self.augment = get_train_augmentations() if augment else None
        self.rng = np.random.default_rng(seed)
        # Repeat dataset to get more cloud variations per epoch
        # (each repetition gets different random clouds/augmentations)
        self.epoch_multiplier = epoch_multiplier

    def __len__(self) -> int:
        return len(self.patch_paths) * self.epoch_multiplier

    def reseed(self, epoch: int) -> None:
        """Re-randomize the RNG each epoch for different cloud patterns."""
        self.rng = np.random.default_rng(epoch * 31337 + 42)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Map the multiplied index back to the actual patch
        real_idx = idx % len(self.patch_paths)
        clean = np.load(self.patch_paths[real_idx]).astype(np.float32)  # (H, W, C) in [0,1]

        # Ensure values are in [0, 1]
        if clean.max() > 1.5:
            clean = clean / max(clean.max(), 1e-6)
        clean = np.clip(clean, 0, 1)

        h, w = clean.shape[:2]

        if self.augment is not None:
            clean = self.augment(image=clean)["image"]

        # Generate diverse synthetic cloud
        cloud_mask_soft = generate_synthetic_cloud_mask(
            size=h, cloud_type="auto", rng=self.rng,
        )
        cloudy = apply_synthetic_cloud(
            clean, cloud_mask_soft,
            cloud_brightness=self.rng.uniform(0.70, 1.0),
            add_shadow=True,
            add_tint=True,
            rng=self.rng,
        )

        # Hard binary version of the mask (what a real cloud detector would give us)
        cloud_mask_hard = (cloud_mask_soft > 0.3).astype(np.float32)

        model_input = np.concatenate([cloudy, cloud_mask_hard[..., np.newaxis]], axis=-1)

        # To (C, H, W) tensors
        model_input_t = torch.from_numpy(np.transpose(model_input, (2, 0, 1)))
        target_t = torch.from_numpy(np.transpose(clean, (2, 0, 1)))
        mask_t = torch.from_numpy(cloud_mask_hard[np.newaxis, ...])

        return model_input_t, target_t, mask_t
