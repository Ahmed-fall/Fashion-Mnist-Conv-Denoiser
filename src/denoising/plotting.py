"""Publication-ready matplotlib visualizations for denoising experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from denoising.config import ExperimentConfig
from denoising.data import add_gaussian_noise
from denoising.metrics import compute_psnr
from denoising.models import MODEL_LABELS

COLORS = {
    "noisy_input": "#7f8c8d",
    "mlp_ae": "#e67e22",
    "conv_ae": "#2980b9",
    "skip_conv_ae": "#27ae60",
}


def plot_loss_curves(
    histories: dict[str, dict[str, list[float]]], output_path: Path
) -> None:
    """Plot training/validation MSE and validation PSNR across epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)

    ax_loss, ax_psnr = axes
    for name, hist in histories.items():
        epochs = range(1, len(hist["train_mse"]) + 1)
        label = MODEL_LABELS.get(name, name)
        color = COLORS.get(name)
        ax_loss.plot(epochs, hist["train_mse"], linestyle="--", color=color, alpha=0.6, label=f"{label} (Train)")
        ax_loss.plot(epochs, hist["val_mse"], linewidth=2.0, color=color, label=f"{label} (Val)")
        ax_psnr.plot(epochs, hist["val_psnr"], linewidth=2.0, marker="o", markersize=3.5, color=color, label=label)

    ax_loss.set_title("MSE Loss Curves (Train vs. Fixed Validation)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8, ncol=2)

    ax_psnr.set_title("Validation PSNR Over Training")
    ax_psnr.set_xlabel("Epoch")
    ax_psnr.set_ylabel("PSNR (dB)")
    ax_psnr.grid(True, alpha=0.3)
    ax_psnr.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(
    test_metrics: dict[str, dict[str, float]],
    param_counts: dict[str, int],
    noise_std: float,
    output_path: Path,
) -> None:
    """Plot bar charts comparing Test MSE, PSNR, and SSIM across baselines."""
    names = list(test_metrics.keys())
    short_names = {
        "noisy_input": "Noisy Input",
        "mlp_ae": "MLP AE",
        "conv_ae": "Conv AE",
        "skip_conv_ae": "Skip-Conv",
    }
    labels = [
        f"{short_names.get(n, n)}\n({param_counts[n] / 1e3:.1f}k)"
        if n in param_counts
        else f"{short_names.get(n, n)}\n(0)"
        for n in names
    ]
    bar_colors = [COLORS.get(n, "#34495e") for n in names]

    specs = [
        ("mse", "Test MSE (Lower is Better)", "MSE", ".4f"),
        ("psnr", "Test PSNR (Higher is Better)", "PSNR (dB)", ".2f"),
        ("ssim", "Test SSIM (Higher is Better)", "SSIM", ".4f"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=200)
    for ax, (key, title, ylabel, fmt) in zip(axes, specs):
        values = [test_metrics[n][key] for n in names]
        bars = ax.bar(range(len(names)), values, color=bar_colors, edgecolor="black", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0, max(values) * 1.18)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(values) * 0.02,
                format(val, fmt),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        f"Fashion-MNIST Test Set Restoration Performance ($\\sigma = {noise_std:.2f}$)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_sweep(
    sweep_results: dict[str, dict[float, dict[str, float]]],
    train_noise_std: float,
    output_path: Path,
) -> None:
    """Plot PSNR and SSIM degradation across test noise intensities."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)
    sigmas = sorted(next(iter(sweep_results.values())).keys())

    for ax, metric, ylabel, title in [
        (axes[0], "psnr", "PSNR (dB)", "PSNR vs. Noise Intensity"),
        (axes[1], "ssim", "SSIM", "SSIM vs. Noise Intensity"),
    ]:
        for name, by_sigma in sweep_results.items():
            vals = [by_sigma[s][metric] for s in sigmas]
            ax.plot(
                sigmas,
                vals,
                marker="o",
                linewidth=2.0,
                color=COLORS.get(name),
                label=MODEL_LABELS.get(name, name),
            )
        ax.axvline(
            train_noise_std,
            color="black",
            linestyle=":",
            linewidth=1.3,
            label=f"Train $\\sigma={train_noise_std:.2f}$",
        )
        ax.set_title(title)
        ax.set_xlabel("Gaussian Noise Std ($\\sigma$)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sigmas)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_visual_grid(
    models_by_name: dict[str, nn.Module],
    test_dataset: Dataset,
    cfg: ExperimentConfig,
    device: torch.device,
    output_path: Path,
    num_samples: int = 8,
) -> None:
    """Save a side-by-side grid: Clean, Noisy, and each model's denoised output."""
    # Pick one example from each of the first `num_samples` Fashion-MNIST classes.
    selected_imgs = []
    seen_classes: set[int] = set()
    for img, label in test_dataset:
        cls_idx = int(label)
        if cls_idx not in seen_classes and cls_idx < num_samples:
            seen_classes.add(cls_idx)
            selected_imgs.append((cls_idx, img))
        if len(selected_imgs) == num_samples:
            break
    selected_imgs.sort(key=lambda item: item[0])

    clean = torch.stack([img for _, img in selected_imgs], dim=0).to(device)
    gen = torch.Generator().manual_seed(cfg.test_noise_seed)
    noisy = add_gaussian_noise(clean, noise_std=cfg.train_noise_std, generator=gen)

    rows: list[tuple[str, np.ndarray, list[float] | None]] = [
        ("Clean Target", clean.squeeze(1).cpu().numpy(), None),
        (
            f"Noisy ($\\sigma={cfg.train_noise_std:.2f}$)",
            noisy.squeeze(1).cpu().numpy(),
            compute_psnr(noisy, clean).cpu().tolist(),
        ),
    ]

    for name, model in models_by_name.items():
        model.eval()
        pred = model(noisy)
        psnrs = compute_psnr(pred, clean).cpu().tolist()
        rows.append((MODEL_LABELS.get(name, name), pred.squeeze(1).cpu().numpy(), psnrs))

    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows, num_samples, figsize=(num_samples * 1.55, n_rows * 1.65), dpi=200
    )

    class_names = getattr(
        test_dataset,
        "classes",
        [f"Class {i}" for i in range(num_samples)],
    )

    for r_idx, (row_label, imgs_np, psnrs) in enumerate(rows):
        for c_idx in range(num_samples):
            ax = axes[r_idx, c_idx]
            ax.imshow(imgs_np[c_idx], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(class_names[selected_imgs[c_idx][0]], fontsize=8.5)
            if psnrs is not None:
                ax.set_xlabel(f"{psnrs[c_idx]:.1f} dB", fontsize=7.5, labelpad=2)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=9, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle(
        f"Qualitative Denoising Comparison on Fashion-MNIST ($\\sigma = {cfg.train_noise_std:.2f}$)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
