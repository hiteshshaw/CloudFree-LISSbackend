"""
inference.py
-------------
Stage 5: run the trained model on a real cloudy image + cloud mask, and
stitch patch-level predictions back into a full-resolution reconstruction.

Handles arbitrary-sized inputs by:
    1. Padding to a multiple of PATCH_SIZE.
    2. Tiling into overlapping patches (so seams get blended, not stitched
       hard-edge).
    3. Running the U-Net on each patch.
    4. Blending overlapping predictions with a smooth (Hann-window-ish) mask
       to avoid visible tile boundaries.
    5. Cropping back to the original size.

If no trained checkpoint exists yet, this module trains nothing itself but
will clearly warn and fall back to a freshly-initialized (untrained) model
so the API never hard-crashes during a demo — output quality will simply
be poor until train.py has been run.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from app.config import (
    DEVICE, CHECKPOINT_PATH, PATCH_SIZE, MODEL_IN_CHANNELS,
)
from app.model import build_model
from app.core.geo_utils import pad_to_multiple


def load_model(checkpoint_path: str = CHECKPOINT_PATH, device: str = DEVICE) -> torch.nn.Module:
    """Load the trained U-Net. Falls back to random-init weights with a warning if no checkpoint exists."""
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    model = build_model(device)

    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[inference] Loaded checkpoint from {checkpoint_path} "
              f"(epoch={checkpoint.get('epoch', '?')}, val_loss={checkpoint.get('val_loss', float('nan')):.4f})")
    else:
        print(f"[inference] WARNING: no checkpoint found at {checkpoint_path}. "
              f"Using an UNTRAINED model — run train.py first for real results. "
              f"Proceeding anyway so the demo pipeline doesn't crash.")

    model.eval()
    return model


def _blend_weight(patch_size: int) -> np.ndarray:
    """2D separable Hann-like window, used to smoothly blend overlapping tile predictions."""
    w1d = np.hanning(patch_size)
    w1d = np.clip(w1d, 0.1, 1.0)  # avoid near-zero weights at the very edge killing signal
    return np.outer(w1d, w1d).astype(np.float32)


def reconstruct_image(
    model: torch.nn.Module,
    cloudy_image: np.ndarray,
    cloud_mask: np.ndarray,
    patch_size: int = PATCH_SIZE,
    overlap: int = 64,
    device: str = DEVICE,
) -> np.ndarray:
    """
    Run the model over a full-size cloudy image using overlapping tiles,
    and blend the results into a seamless reconstruction.

    Parameters
    ----------
    cloudy_image : (H, W, C) float32, normalized to [0, 1]
    cloud_mask : (H, W) float32/uint8, 0/1 binary mask
    overlap : how many pixels adjacent tiles overlap by (reduces seam artifacts)

    Returns
    -------
    reconstructed : (H, W, C) float32 in [0, 1], same size as the input.
    """
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    orig_h, orig_w = cloudy_image.shape[:2]
    stride = patch_size - overlap

    padded_img, (pad_h, pad_w) = pad_to_multiple(cloudy_image, stride)
    # also pad mask the same way
    mask_3c = cloud_mask[..., np.newaxis].astype(np.float32)
    padded_mask, _ = pad_to_multiple(mask_3c, stride)
    padded_mask = padded_mask[..., 0]

    # Extra pad so the last tile of size patch_size always fits
    extra_h = max(0, patch_size - padded_img.shape[0])
    extra_w = max(0, patch_size - padded_img.shape[1])
    if extra_h or extra_w:
        padded_img = np.pad(padded_img, ((0, extra_h), (0, extra_w), (0, 0)), mode="reflect")
        padded_mask = np.pad(padded_mask, ((0, extra_h), (0, extra_w)), mode="reflect")

    h, w = padded_img.shape[:2]
    channels = padded_img.shape[2]

    accum = np.zeros((h, w, channels), dtype=np.float32)
    weight_accum = np.zeros((h, w, 1), dtype=np.float32)
    blend_window = _blend_weight(patch_size)[..., np.newaxis]

    def _tile_starts(total: int, size: int, step: int) -> list:
        """
        Precompute a deduplicated, strictly-increasing list of tile start
        offsets covering [0, total - size], always including the final
        flush-with-the-edge position. A precomputed list (instead of a
        while-loop that snaps to the edge) avoids any risk of an infinite
        loop when `step` doesn't evenly divide the available span.
        """
        if total <= size:
            return [0]
        starts = list(range(0, total - size + 1, step))
        last = total - size
        if starts[-1] != last:
            starts.append(last)
        return starts

    top_positions = _tile_starts(h, patch_size, stride)
    left_positions = _tile_starts(w, patch_size, stride)

    model.eval()
    with torch.no_grad():
        for top in top_positions:
            for left in left_positions:
                img_patch = padded_img[top:top + patch_size, left:left + patch_size]
                mask_patch = padded_mask[top:top + patch_size, left:left + patch_size]

                model_in = np.concatenate([img_patch, mask_patch[..., np.newaxis]], axis=-1)
                tensor_in = torch.from_numpy(np.transpose(model_in, (2, 0, 1))).unsqueeze(0).float().to(device)

                pred = model(tensor_in)[0].cpu().numpy()  # (C, ph, pw)
                pred = np.transpose(pred, (1, 2, 0))       # (ph, pw, C)

                accum[top:top + patch_size, left:left + patch_size] += pred * blend_window
                weight_accum[top:top + patch_size, left:left + patch_size] += blend_window

    weight_accum = np.clip(weight_accum, 1e-6, None)
    blended = accum / weight_accum

    # Crop back to the original (pre-padding) size
    reconstructed = blended[:orig_h, :orig_w]
    return np.clip(reconstructed, 0, 1).astype(np.float32)


def composite_with_mask(
    original: np.ndarray,
    reconstructed: np.ndarray,
    cloud_mask: np.ndarray,
) -> np.ndarray:
    """
    Only replace pixels under the cloud mask with the model's prediction;
    keep original (already cloud-free) pixels untouched. This avoids the
    model needlessly altering perfectly good ground pixels outside clouds.
    """
    alpha = cloud_mask[..., np.newaxis].astype(np.float32)
    return (original * (1 - alpha) + reconstructed * alpha).astype(np.float32)


def run_inference(
    cloudy_image: np.ndarray,
    cloud_mask: np.ndarray,
    model: Optional[torch.nn.Module] = None,
    checkpoint_path: str = CHECKPOINT_PATH,
    device: str = DEVICE,
    composite_only_cloud_area: bool = True,
) -> np.ndarray:
    """
    Full inference entry point used by the API and CLI.

    cloudy_image : (H, W, C) normalized float32 [0,1]
    cloud_mask : (H, W) binary 0/1
    """
    if model is None:
        model = load_model(checkpoint_path, device)

    reconstructed = reconstruct_image(model, cloudy_image, cloud_mask, device=device)

    if composite_only_cloud_area:
        reconstructed = composite_with_mask(cloudy_image, reconstructed, cloud_mask)

    return reconstructed


if __name__ == "__main__":
    # Smoke test with random data so this module can be exercised standalone.
    rng = np.random.default_rng(0)
    demo_img = rng.uniform(0, 1, size=(512, 512, 3)).astype(np.float32)
    demo_mask = np.zeros((512, 512), dtype=np.float32)
    demo_mask[100:300, 150:400] = 1.0

    model = load_model()
    result = run_inference(demo_img, demo_mask, model=model)
    print(f"[inference] Reconstructed output shape: {result.shape}, range=({result.min():.3f}, {result.max():.3f})")
