"""
model.py
--------
Checkpoint-compatible U-Net for image-to-image cloud removal.

Input:  cloudy LISS-IV bands plus one binary cloud-mask channel.
Output: reconstructed cloud-free image, same spatial size, NUM_BANDS channels.

This architecture intentionally matches the saved checkpoint at
checkpoints/unet_cloud_removal.pth. Keep the module names stable unless the
checkpoint is retrained with a new architecture.
"""

import torch
import torch.nn as nn

from app.config import MODEL_IN_CHANNELS, MODEL_OUT_CHANNELS, UNET_BASE_CHANNELS


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downscale with maxpool followed by ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upscale, concatenate encoder skip features, then apply ConvBlock."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upconv(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CloudRemovalUNet(nn.Module):
    """4-level U-Net matching the current trained checkpoint."""

    def __init__(
        self,
        in_channels: int = MODEL_IN_CHANNELS,
        out_channels: int = MODEL_OUT_CHANNELS,
        base_channels: int = UNET_BASE_CHANNELS,
    ):
        super().__init__()
        c = base_channels

        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = Down(c, c * 2)
        self.enc3 = Down(c * 2, c * 4)
        self.enc4 = Down(c * 4, c * 8)
        self.bottleneck = Down(c * 8, c * 16)

        self.dec4 = Up(c * 16, c * 8)
        self.dec3 = Up(c * 8, c * 4)
        self.dec2 = Up(c * 4, c * 2)
        self.dec1 = Up(c * 2, c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        return self.out_act(self.out_conv(d1))


def build_model(device: str = "cpu") -> CloudRemovalUNet:
    model = CloudRemovalUNet()
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = build_model()
    dummy = torch.randn(2, MODEL_IN_CHANNELS, 256, 256)
    out = model(dummy)
    print(f"[model] Input shape:  {tuple(dummy.shape)}")
    print(f"[model] Output shape: {tuple(out.shape)}")
    print(f"[model] Trainable parameters: {count_parameters(model):,}")
