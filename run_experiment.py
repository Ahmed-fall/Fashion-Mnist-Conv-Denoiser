"""CLI entrypoint to train, evaluate, and plot Fashion-MNIST denoising baselines."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from denoising.config import ExperimentConfig
from denoising.data import get_dataloaders
from denoising.engine import evaluate_noise_sweep, train_model
from denoising.models import MODEL_LABELS, build_model
from denoising.plotting import (
    plot_loss_curves,
    plot_metric_comparison,
    plot_noise_sweep,
    plot_visual_grid,
)
from denoising.utils import count_parameters, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Fashion-MNIST denoising autoencoders."
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--noise-std", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_noise_std=args.noise_std,
        output_dir=args.output_dir,
    )

    set_seed(cfg.seed)
    device = get_device()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cfg.output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Train noise std: {cfg.train_noise_std} | Epochs: {cfg.epochs}")
    train_loader, val_loader, test_dataset = get_dataloaders(cfg)

    models_by_name: dict[str, torch.nn.Module] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    param_counts: dict[str, int] = {}
    train_times: dict[str, float] = {}

    for name in cfg.model_names:
        set_seed(cfg.seed)
        model = build_model(name)
        n_params = count_parameters(model)
        param_counts[name] = n_params
        print(f"\n=== Training {MODEL_LABELS[name]} ({n_params:,} params) ===")

        result = train_model(model, train_loader, val_loader, cfg, device)
        models_by_name[name] = model
        histories[name] = result["history"]
        train_times[name] = result["train_seconds"]
        torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")

    print("\n=== Evaluating Noise-Intensity Sweep on Test Set ===")
    sweep_results = evaluate_noise_sweep(models_by_name, test_dataset, cfg, device)
    in_dist_metrics = {
        name: by_sigma[cfg.train_noise_std] for name, by_sigma in sweep_results.items()
    }

    print(f"\nTest Metrics at sigma = {cfg.train_noise_std:.2f}:")
    print(f"{'Model':<24} {'Params':>10} {'MSE':>10} {'PSNR (dB)':>12} {'SSIM':>10}")
    print("-" * 70)
    for name, m in in_dist_metrics.items():
        p_str = f"{param_counts[name]:,}" if name in param_counts else "0"
        print(
            f"{MODEL_LABELS[name]:<24} {p_str:>10} "
            f"{m['mse']:>10.5f} {m['psnr']:>12.2f} {m['ssim']:>10.4f}"
        )

    # Save plots
    plot_loss_curves(histories, cfg.output_dir / "loss_curves.png")
    plot_metric_comparison(
        in_dist_metrics,
        param_counts,
        cfg.train_noise_std,
        cfg.output_dir / "metric_comparison.png",
    )
    plot_noise_sweep(
        sweep_results,
        cfg.train_noise_std,
        cfg.output_dir / "noise_sweep.png",
    )
    plot_visual_grid(
        models_by_name,
        test_dataset,
        cfg,
        device,
        cfg.output_dir / "denoising_grid.png",
    )

    # Save structured metrics JSON
    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "param_counts": param_counts,
        "train_seconds": train_times,
        "histories": histories,
        "test_sweep": {
            name: {str(sigma): metrics for sigma, metrics in by_sigma.items()}
            for name, by_sigma in sweep_results.items()
        },
    }
    with open(cfg.output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll artifacts saved to: {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()
