"""
losses.py
---------
Loss functions for training the cloud-removal U-Net.

We combine:
    - L1 (mean absolute error): encourages pixel-accurate reconstruction,
      robust to outliers compared to L2.
    - SSIM (structural similarity): encourages perceptually/structurally
      coherent output (edges, texture) rather than just blurry pixel averages,
      which L1 alone tends to produce.
    - Edge-aware loss: penalizes differences in edge/gradient structure,
      especially important at cloud boundaries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import L1_WEIGHT, SSIM_WEIGHT, EDGE_WEIGHT


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window_2d = g.t() @ g  # outer product -> (window_size, window_size)
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, max_val: float = 1.0) -> torch.Tensor:
    """
    Differentiable SSIM between two batches of images, shape (B, C, H, W),
    values expected in [0, max_val]. Returns a scalar in [-1, 1] (mean over
    batch/channels/spatial), where 1.0 = identical.
    """
    channels = img1.shape[1]
    window = _gaussian_window(window_size, sigma=1.5, channels=channels, device=img1.device, dtype=img1.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    """1 - SSIM, so lower is better (consistent with other PyTorch losses)."""

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim(pred, target, window_size=self.window_size)


class EdgeLoss(nn.Module):
    """
    Edge-aware loss using Sobel filters to extract gradients.
    Penalizes differences in edge structure between prediction and target,
    which is critical at cloud boundaries where artifacts (blurring,
    color shifts, seams) are most visible to the human eye.
    """

    def __init__(self):
        super().__init__()
        # Sobel kernels for horizontal and vertical edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        # Register as buffers so they move to the correct device automatically
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _edge_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-channel edge magnitude using Sobel filters."""
        B, C, H, W = x.shape
        # Apply Sobel to each channel independently
        x_flat = x.view(B * C, 1, H, W)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        return magnitude.view(B, C, H, W)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_edges = self._edge_magnitude(pred)
        target_edges = self._edge_magnitude(target)
        return F.l1_loss(pred_edges, target_edges)


class LaplacianPyramidLoss(nn.Module):
    """
    Multi-scale frequency loss using a Laplacian pyramid decomposition.
    Encourages the model to reproduce both coarse structure and fine detail
    at multiple scales, rather than just matching pixel values at full
    resolution (which tends to produce blurry outputs).
    """

    def __init__(self, num_levels: int = 3):
        super().__init__()
        self.num_levels = num_levels

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, 2)

    def _upsample(self, x: torch.Tensor, target_size: tuple) -> torch.Tensor:
        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)

    def _laplacian_pyramid(self, img: torch.Tensor) -> list:
        pyramid = []
        current = img
        for _ in range(self.num_levels - 1):
            down = self._downsample(current)
            up = self._upsample(down, current.shape[-2:])
            pyramid.append(current - up)  # high-frequency residual at this scale
            current = down
        pyramid.append(current)  # coarsest level
        return pyramid

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_pyramid = self._laplacian_pyramid(pred)
        target_pyramid = self._laplacian_pyramid(target)
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        for p_level, t_level in zip(pred_pyramid, target_pyramid):
            loss = loss + F.l1_loss(p_level, t_level)
        return loss / self.num_levels


class CloudRemovalLoss(nn.Module):
    """
    Combined multi-component loss:
        loss = L1_WEIGHT * L1 + SSIM_WEIGHT * (1 - SSIM) + EDGE_WEIGHT * EdgeLoss

    Optionally weights the loss higher inside the cloud-masked region, since
    that's the area the model actually needs to *hallucinate* — pixels
    outside the mask are largely a reconstruction/identity task.
    """

    def __init__(
        self,
        l1_weight: float = L1_WEIGHT,
        ssim_weight: float = SSIM_WEIGHT,
        edge_weight: float = EDGE_WEIGHT,
        mask_boost: float = 3.0,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight
        self.mask_boost = mask_boost
        self.l1 = nn.L1Loss(reduction="none")
        self.ssim_loss = SSIMLoss()
        self.edge_loss = EdgeLoss()
        self.lap_loss = LaplacianPyramidLoss(num_levels=3)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, cloud_mask: torch.Tensor = None) -> dict:
        l1_map = self.l1(pred, target)

        if cloud_mask is not None:
            # cloud_mask: (B, 1, H, W) of 0/1 -> upweight cloudy pixels
            weight = 1.0 + (self.mask_boost - 1.0) * cloud_mask
            l1_value = (l1_map * weight).mean()
        else:
            l1_value = l1_map.mean()

        ssim_value = self.ssim_loss(pred, target)
        edge_value = self.edge_loss(pred, target)
        lap_value = self.lap_loss(pred, target)

        # Laplacian loss is folded into the edge weight (both address frequency fidelity)
        total = (
            self.l1_weight * l1_value
            + self.ssim_weight * ssim_value
            + self.edge_weight * (edge_value + lap_value) * 0.5
        )

        return {
            "loss": total,
            "l1": l1_value.detach(),
            "ssim_loss": ssim_value.detach(),
            "edge_loss": edge_value.detach(),
        }
