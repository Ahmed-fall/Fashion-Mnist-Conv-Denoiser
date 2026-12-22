"""Image restoration metrics: MSE, PSNR, and SSIM in pure PyTorch."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=8)
def _gaussian_window(
    window_size: int, sigma: float, channels: int, device_str: str, dtype_str: str
) -> torch.Tensor:
    """Create a cached normalized 2D Gaussian kernel for SSIM computation."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    window = kernel_2d.expand(channels, 1, window_size, window_size).contiguous()
    dtype = getattr(torch, dtype_str.replace("torch.", ""))
    return window.to(device=torch.device(device_str), dtype=dtype)


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-image MSE of shape (N,) for NCHW tensors in [0, 1]."""
    return torch.mean((pred - target) ** 2, dim=(1, 2, 3))


def compute_psnr(
    pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0
) -> torch.Tensor:
    """Return per-image PSNR in dB of shape (N,) for NCHW tensors in [0, 1]."""
    mse = torch.clamp(compute_mse(pred, target), min=1e-10)
    return 10.0 * torch.log10((max_val**2) / mse)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    max_val: float = 1.0,
) -> torch.Tensor:
    """Return per-image SSIM in [0, 1] of shape (N,) using Wang et al. (2004)."""
    channels = pred.shape[1]
    window = _gaussian_window(
        window_size, sigma, channels, str(pred.device), str(pred.dtype)
    )
    pad = window_size // 2

    mu1 = F.conv2d(pred, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator
    return ssim_map.mean(dim=(1, 2, 3))
