"""Centralized experiment configuration."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Hyperparameters, seeds, and paths for denoising experiments."""

    seed: int = 42
    val_noise_seed: int = 1001
    test_noise_seed: int = 2002

    train_size: int = 50_000
    val_size: int = 10_000
    batch_size: int = 128
    num_workers: int = 2

    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4

    train_noise_std: float = 0.25
    eval_noise_levels: tuple[float, ...] = (0.10, 0.20, 0.25, 0.35, 0.50)

    model_names: tuple[str, ...] = ("mlp_ae", "conv_ae", "skip_conv_ae")

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
