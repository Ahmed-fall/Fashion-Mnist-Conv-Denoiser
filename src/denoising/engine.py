"""Training and evaluation loops for denoising models."""

import copy
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from denoising.config import ExperimentConfig
from denoising.data import add_gaussian_noise, make_fixed_noisy_loader
from denoising.metrics import compute_mse, compute_psnr, compute_ssim


@torch.no_grad()
def evaluate_loader(
    model: Optional[nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate MSE, PSNR, and SSIM over a fixed (noisy, clean, label) loader.

    If `model` is None, evaluates the raw noisy inputs directly as a reference.
    """
    if model is not None:
        model.eval()

    total_mse = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_samples = 0

    for noisy, clean, _ in loader:
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        pred = noisy if model is None else model(noisy)

        batch_n = clean.shape[0]
        total_mse += compute_mse(pred, clean).sum().item()
        total_psnr += compute_psnr(pred, clean).sum().item()
        total_ssim += compute_ssim(pred, clean).sum().item()
        total_samples += batch_n

    return {
        "mse": total_mse / total_samples,
        "psnr": total_psnr / total_samples,
        "ssim": total_ssim / total_samples,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict:
    """Train a denoising model with dynamic training noise and fixed val noise."""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs
    )

    history: dict[str, list[float]] = {
        "train_mse": [],
        "val_mse": [],
        "val_psnr": [],
        "val_ssim": [],
    }
    best_val_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    start_time = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for clean, _ in train_loader:
            clean = clean.to(device, non_blocking=True)
            noisy = add_gaussian_noise(clean, noise_std=cfg.train_noise_std)

            optimizer.zero_grad(set_to_none=True)
            pred = model(noisy)
            loss = criterion(pred, clean)
            loss.backward()
            optimizer.step()

            batch_n = clean.shape[0]
            running_loss += loss.item() * batch_n
            total_samples += batch_n

        scheduler.step()
        train_mse = running_loss / total_samples
        val_metrics = evaluate_loader(model, val_loader, device)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_metrics["mse"])
        history["val_psnr"].append(val_metrics["psnr"])
        history["val_ssim"].append(val_metrics["ssim"])

        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  Epoch {epoch:02d}/{cfg.epochs} | "
            f"Train MSE: {train_mse:.5f} | "
            f"Val MSE: {val_metrics['mse']:.5f} | "
            f"Val PSNR: {val_metrics['psnr']:.2f} dB | "
            f"Val SSIM: {val_metrics['ssim']:.4f}"
        )

    elapsed = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_val_mse": best_val_mse,
        "train_seconds": elapsed,
    }


def evaluate_noise_sweep(
    models_by_name: dict[str, nn.Module],
    test_dataset: Dataset,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, dict[float, dict[str, float]]]:
    """Evaluate all models and the noisy-input baseline across noise levels."""
    results: dict[str, dict[float, dict[str, float]]] = {
        "noisy_input": {},
        **{name: {} for name in models_by_name},
    }

    for idx, sigma in enumerate(cfg.eval_noise_levels):
        # Deterministic per-sigma seed so all models see identical test corruption.
        loader = make_fixed_noisy_loader(
            test_dataset,
            noise_std=sigma,
            seed=cfg.test_noise_seed + idx,
            batch_size=cfg.batch_size,
        )
        results["noisy_input"][sigma] = evaluate_loader(None, loader, device)
        for name, model in models_by_name.items():
            results[name][sigma] = evaluate_loader(model, loader, device)

    return results
