"""Controlled autoencoder architectures for Fashion-MNIST (1x28x28) denoising."""

import torch
import torch.nn as nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution with padding=1, BatchNorm, and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class MLPAutoencoder(nn.Module):
    """Non-spatial fully-connected autoencoder baseline (784 -> 256 -> 64 -> 256 -> 784)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        out = self.decoder(z)
        return out.view(-1, 1, 28, 28)


class _ConvBackbone(nn.Module):
    """Shared encoder-decoder backbone for plain and skip-connected ConvAEs.

    Uses nearest-neighbor upsampling followed by 3x3 convolution instead of
    transposed convolutions to avoid checkerboard artifacts.
    """

    def __init__(self, use_skips: bool) -> None:
        super().__init__()
        self.use_skips = use_skips

        self.enc1 = _conv_block(1, 32)
        self.pool1 = nn.MaxPool2d(2)  # 28x28 -> 14x14
        self.enc2 = _conv_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)  # 14x14 -> 7x7

        self.bottleneck = _conv_block(64, 64)  # 7x7x64 spatial bottleneck

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")  # 7x7 -> 14x14
        self.dec2 = _conv_block(64, 32)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")  # 14x14 -> 28x28
        self.dec1 = _conv_block(32, 32)

        self.out_conv = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2_in = self.up2(b)
        if self.use_skips:
            d2_in = d2_in + e2
        d2 = self.dec2(d2_in)

        d1_in = self.up1(d2)
        if self.use_skips:
            d1_in = d1_in + e1
        d1 = self.dec1(d1_in)

        return self.out_conv(d1)


class ConvAutoencoder(_ConvBackbone):
    """Plain convolutional autoencoder without skip connections."""

    def __init__(self) -> None:
        super().__init__(use_skips=False)


class SkipConvAutoencoder(_ConvBackbone):
    """Convolutional autoencoder with additive multi-scale skip connections."""

    def __init__(self) -> None:
        super().__init__(use_skips=True)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "mlp_ae": MLPAutoencoder,
    "conv_ae": ConvAutoencoder,
    "skip_conv_ae": SkipConvAutoencoder,
}

MODEL_LABELS: dict[str, str] = {
    "noisy_input": "Noisy Input",
    "mlp_ae": "MLP Autoencoder",
    "conv_ae": "Conv Autoencoder",
    "skip_conv_ae": "Skip-Conv Autoencoder",
}


def build_model(name: str) -> nn.Module:
    """Instantiate a registered model architecture by name."""
    if name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_REGISTRY[name]()
